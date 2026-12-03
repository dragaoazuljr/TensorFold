//! Shared device KV for Inkling 2 Mini slots.
//! One virtual address range holds every slot, so the existing ring math and slot stride stay valid.
//! Local rings and convolution state are mapped up front. Global rings map as the cursor advances,
//! in grains, from one budget. A slot that is not in the current call can be copied to ordinary
//! host memory and unmapped when the budget, or the driver, cannot take another grain.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");

const abi = cuda.abi;
const Driver = cuda.Driver;

pub const Error = error{ OutOfMemory, OutOfDeviceMemory, CudaFailed, Unsupported, DriverUnavailable, MissingSymbol };

const Prop = extern struct {
    type: c_int = 1, // CU_MEM_ALLOCATION_TYPE_PINNED
    handle_types: c_int = 0,
    loc_type: c_int = 1, // CU_MEM_LOCATION_TYPE_DEVICE
    loc_id: c_int = 0,
    win32: ?*anyopaque = null,
    compression: u8 = 0,
    rdma: u8 = 0,
    usage: u16 = 0,
    reserved: [4]u8 = .{ 0, 0, 0, 0 },
};
const Access = extern struct { loc_type: c_int = 1, loc_id: c_int, flags: c_int = 3 };

const Api = struct {
    reserve: *const fn (*u64, usize, usize, u64, c_ulonglong) callconv(.c) abi.Result,
    addressFree: *const fn (u64, usize) callconv(.c) abi.Result,
    create: *const fn (*u64, usize, *const Prop, c_ulonglong) callconv(.c) abi.Result,
    release: *const fn (u64) callconv(.c) abi.Result,
    map: *const fn (u64, usize, usize, u64, c_ulonglong) callconv(.c) abi.Result,
    unmap: *const fn (u64, usize) callconv(.c) abi.Result,
    setAccess: *const fn (u64, usize, *const Access, usize) callconv(.c) abi.Result,
    granularity: *const fn (*usize, *const Prop, c_int) callconv(.c) abi.Result,
};

const none: u8 = 255;

pub const Pool = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    lib: std.DynLib,
    api: Api,
    device: abi.Device,
    prop: Prop,
    grain: usize,
    va: u64,
    va_len: usize,
    stride: usize,
    n_slots: usize,
    budget: usize,
    global_used: usize = 0,
    parks: u32 = 0,
    restores: u32 = 0,
    clock: u64 = 0,
    mapped: []bool,
    global: []bool,
    owner: []u8,
    host: []?[]u8,
    stamp: [16]u64 = @splat(0),
    keep: [16]bool = @splat(false),
    pinned: [16]bool = @splat(false), // held for the whole request, so a live slot is not parked mid-prefill
    stream: cuda.Stream = undefined,

    /// Reserve `n_slots` contiguous slot windows. `cache_bytes` is one slot's layout.
    /// `budget` is the global-KV device cap in bytes; `maxInt` does not cap ahead of the driver.
    pub fn open(gpa: std.mem.Allocator, d: *const Driver, cache_bytes: usize, n_slots: usize, budget: usize) Error!*Pool {
        if (n_slots == 0 or n_slots > 16 or cache_bytes == 0) return error.Unsupported;
        var device: abi.Device = 0;
        if (d.api.cuCtxGetDevice(&device) != abi.success) return error.CudaFailed;
        var vmm_ok: c_int = 0;
        if (d.api.cuDeviceGetAttribute(&vmm_ok, .virtual_memory_management_supported, device) != abi.success or vmm_ok == 0)
            return error.Unsupported;
        var lib = std.DynLib.open("libcuda.so.1") catch return error.DriverUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        const names = .{ .{ "reserve", "cuMemAddressReserve" }, .{ "addressFree", "cuMemAddressFree" }, .{ "create", "cuMemCreate" }, .{ "release", "cuMemRelease" }, .{ "map", "cuMemMap" }, .{ "unmap", "cuMemUnmap" }, .{ "setAccess", "cuMemSetAccess" }, .{ "granularity", "cuMemGetAllocationGranularity" } };
        inline for (names) |n| @field(api, n[0]) = lib.lookup(@FieldType(Api, n[0]), n[1]) orelse return error.MissingSymbol;
        var prop: Prop = .{ .loc_id = device };
        var grain: usize = 0;
        if (api.granularity(&grain, &prop, 1) != abi.success or grain == 0) return error.Unsupported;
        grain = @max(grain, 2 << 20);
        const stride = std.mem.alignForward(usize, cache_bytes, grain);
        const va_len = std.mem.alignForward(usize, n_slots * stride, grain);
        var va: u64 = 0;
        if (api.reserve(&va, va_len, grain, 0, 0) != abi.success) return error.CudaFailed;
        errdefer _ = api.addressFree(va, va_len);
        const grains = va_len / grain;
        const pool = gpa.create(Pool) catch return error.OutOfMemory;
        errdefer gpa.destroy(pool);
        const mapped = gpa.alloc(bool, grains) catch return error.OutOfMemory;
        errdefer gpa.free(mapped);
        const global = gpa.alloc(bool, grains) catch return error.OutOfMemory;
        errdefer gpa.free(global);
        const owner = gpa.alloc(u8, grains) catch return error.OutOfMemory;
        errdefer gpa.free(owner);
        const host = gpa.alloc(?[]u8, grains) catch return error.OutOfMemory;
        @memset(mapped, false);
        @memset(global, false);
        @memset(owner, none);
        @memset(host, null);
        pool.* = .{
            .gpa = gpa,
            .d = d,
            .lib = lib,
            .api = api,
            .device = device,
            .prop = prop,
            .grain = grain,
            .va = va,
            .va_len = va_len,
            .stride = stride,
            .n_slots = n_slots,
            .budget = budget,
            .mapped = mapped,
            .global = global,
            .owner = owner,
            .host = host,
        };
        const mib: u64 = if (budget == std.math.maxInt(usize)) 0 else budget >> 20;
        std.log.info("inkling kv pool: {d} slots, stride {d} MiB, virtual {d} MiB, grain {d} MiB, global budget {d} MiB", .{
            n_slots, stride >> 20, va_len >> 20, grain >> 20, mib,
        });
        return pool;
    }

    pub fn deinit(p: *Pool) void {
        var i: usize = 0;
        while (i < p.mapped.len) : (i += 1) {
            if (p.mapped[i]) _ = p.api.unmap(p.va + i * p.grain, p.grain);
            if (p.host[i]) |h| p.gpa.free(h);
        }
        _ = p.api.addressFree(p.va, p.va_len);
        p.lib.close();
        p.gpa.free(p.mapped);
        p.gpa.free(p.global);
        p.gpa.free(p.owner);
        p.gpa.free(p.host);
    }

    /// Map the sliding-window KV and the convolution state of `slot`. Those grains are never parked.
    pub fn mapFixed(p: *Pool, s: cuda.Stream, layout: *const loop.CacheLayout, plan: *const plan_.Plan, slot: usize) Error!void {
        p.stream = s;
        const base = slot * p.stride;
        for (plan.visits[0..plan.n_visits]) |visit| {
            const layer = plan.at(visit.layer);
            if (layer.kind == .global) continue;
            const region = layout.at(visit.cache_slot);
            try p.cover(slot, base + region.kv_offset, region.kv_bytes, false);
        }
        const conv = layout.at(0).conv_offset;
        if (layout.bytes > conv) try p.cover(slot, base + conv, layout.bytes - conv, false);
    }

    /// Make global rows `[0, upto)` resident for each active slot, parking some other slot when the budget asks.
    pub fn touch(p: *Pool, s: cuda.Stream, layout: *const loop.CacheLayout, plan: *const plan_.Plan, kv_int8: bool, slots: []const usize, upto: []const u32) Error!void {
        p.stream = s;
        @memset(&p.keep, false);
        for (slots, upto) |slot, n| {
            if (slot >= p.n_slots) return error.Unsupported;
            p.keep[slot] = true;
            p.stamp[slot] = p.clock;
            p.clock += 1;
            if (p.slotParked(slot)) try p.restore(slot);
            try p.mapGlobal(layout, plan, kv_int8, slot, n);
        }
    }

    fn mapGlobal(p: *Pool, layout: *const loop.CacheLayout, plan: *const plan_.Plan, kv_int8: bool, slot: usize, upto: u32) Error!void {
        if (upto == 0) return;
        const base = slot * p.stride;
        for (plan.visits[0..plan.n_visits]) |visit| {
            const layer = plan.at(visit.layer);
            if (layer.kind != .global) continue;
            const region = layout.at(visit.cache_slot);
            const head_bytes: u64 = if (kv_int8) @as(u64, layer.heads.dim) + 2 else @as(u64, layer.heads.dim) * 2;
            const denom = 2 * @as(u64, layer.heads.kv) * head_bytes;
            if (denom == 0 or region.kv_bytes % denom != 0) return error.Unsupported;
            const ring: u64 = region.kv_bytes / denom;
            const half: u64 = region.kv_bytes / 2;
            const rows: u64 = @min(upto, ring);
            for (0..2) |side| {
                const side_at = base + region.kv_offset + @as(u64, side) * half;
                for (0..layer.heads.kv) |h| {
                    if (kv_int8) {
                        const q = side_at + @as(u64, h) * ring * layer.heads.dim;
                        try p.cover(slot, q, rows * layer.heads.dim, true);
                        const sc = side_at + @as(u64, layer.heads.kv) * ring * layer.heads.dim + @as(u64, h) * ring * 2;
                        try p.cover(slot, sc, rows * 2, true);
                    } else {
                        const row = @as(u64, layer.heads.dim) * 2;
                        try p.cover(slot, side_at + @as(u64, h) * ring * row, rows * row, true);
                    }
                }
            }
        }
    }

    fn cover(p: *Pool, slot: usize, at: u64, len: u64, global_row: bool) Error!void {
        if (len == 0) return;
        var pos = at;
        const end = at + len;
        while (pos < end) {
            const idx = pos / p.grain;
            try p.ensureGrain(slot, idx, global_row);
            pos = (idx + 1) * p.grain;
        }
    }

    fn ensureGrain(p: *Pool, slot: usize, idx: usize, global_row: bool) Error!void {
        if (idx >= p.mapped.len) return error.Unsupported;
        if (p.mapped[idx]) return;
        if (p.host[idx] != null) return error.CudaFailed; // a parked grain is restored with its slot, not piecemeal
        const off = idx * p.grain;
        try p.createMap(off);
        p.mapped[idx] = true;
        p.owner[idx] = @intCast(slot);
        p.global[idx] = global_row;
        if (global_row) p.global_used += p.grain;
    }

    fn overBudget(p: *const Pool) bool {
        if (p.budget == std.math.maxInt(usize)) return false;
        return p.global_used + p.grain > p.budget;
    }

    fn createMap(p: *Pool, off: usize) Error!void {
        var tries: usize = 0;
        while (true) {
            if (p.overBudget()) {
                if (!try p.parkOne()) return error.OutOfDeviceMemory;
                continue;
            }
            var handle: u64 = 0;
            const rc = p.api.create(&handle, p.grain, &p.prop, 0);
            if (rc != abi.success) {
                tries += 1;
                if (tries <= p.n_slots and try p.parkOne()) continue;
                std.log.err("inkling kv pool: cuMemCreate failed ({d}) with {d} MiB of global KV mapped", .{ rc, p.global_used >> 20 });
                return error.OutOfDeviceMemory;
            }
            const at = p.va + off;
            if (p.api.map(at, p.grain, 0, handle, 0) != abi.success) {
                _ = p.api.release(handle);
                return error.CudaFailed;
            }
            const desc: Access = .{ .loc_id = p.device };
            if (p.api.setAccess(at, p.grain, &desc, 1) != abi.success) {
                _ = p.api.unmap(at, p.grain);
                _ = p.api.release(handle);
                return error.CudaFailed;
            }
            _ = p.api.release(handle); // the mapping keeps the allocation alive until unmap
            return;
        }
    }

    fn slotParked(p: *const Pool, slot: usize) bool {
        for (p.host, 0..) |h, i| if (h != null and p.owner[i] == slot) return true;
        return false;
    }

    fn restore(p: *Pool, slot: usize) Error!void {
        p.stream.synchronize() catch return error.CudaFailed;
        var bytes: usize = 0;
        for (p.host, 0..) |maybe, i| {
            const h = maybe orelse continue;
            if (p.owner[i] != slot) continue;
            const off = i * p.grain;
            try p.createMap(off);
            if (p.d.api.cuMemcpyHtoD_v2(p.va + off, h.ptr, h.len) != abi.success) return error.CudaFailed;
            p.gpa.free(h);
            p.host[i] = null;
            p.mapped[i] = true;
            if (p.global[i]) p.global_used += p.grain;
            bytes += p.grain;
        }
        p.restores += 1;
        std.log.info("inkling kv pool: restored slot {d} from host ({d} MiB)", .{ slot, bytes >> 20 });
    }

    fn parkOne(p: *Pool) Error!bool {
        var best: ?usize = null;
        var best_stamp: u64 = std.math.maxInt(u64);
        var slot: usize = 0;
        while (slot < p.n_slots) : (slot += 1) {
            if (p.keep[slot] or p.pinned[slot]) continue;
            if (!p.hasGlobal(slot)) continue;
            if (p.stamp[slot] < best_stamp) {
                best = slot;
                best_stamp = p.stamp[slot];
            }
        }
        const victim = best orelse return false;
        p.stream.synchronize() catch return error.CudaFailed;
        var bytes: usize = 0;
        for (p.mapped, 0..) |live, i| {
            if (!live or p.owner[i] != victim or !p.global[i]) continue;
            const h = p.gpa.alloc(u8, p.grain) catch return error.OutOfMemory;
            errdefer p.gpa.free(h);
            const off = i * p.grain;
            if (p.d.api.cuMemcpyDtoH_v2(h.ptr, p.va + off, p.grain) != abi.success) return error.CudaFailed;
            if (p.api.unmap(p.va + off, p.grain) != abi.success) return error.CudaFailed;
            p.mapped[i] = false;
            p.host[i] = h;
            p.global_used -= p.grain;
            bytes += p.grain;
        }
        p.parks += 1;
        std.log.info("inkling kv pool: parked slot {d} ({d} MiB on host, {d} MiB global still mapped)", .{ victim, bytes >> 20, p.global_used >> 20 });
        return true;
    }

    /// A live request holds its slot until the runtime releases the stream.
    pub fn hold(p: *Pool, slot: usize) void {
        if (slot < p.n_slots) p.pinned[slot] = true;
    }

    pub fn unhold(p: *Pool, slot: usize) void {
        if (slot < p.n_slots) p.pinned[slot] = false;
    }

    fn hasGlobal(p: *const Pool, slot: usize) bool {
        for (p.mapped, p.global, p.owner) |live, glob, who| if (live and glob and who == slot) return true;
        return false;
    }
};

/// MiB cap from `TF_INKLING2_KV_POOL_MIB`. Unset means the driver is the only cap.
pub fn budgetFromEnv() usize {
    const raw = std.c.getenv("TF_INKLING2_KV_POOL_MIB") orelse return std.math.maxInt(usize);
    const n = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return std.math.maxInt(usize);
    if (n == 0) return std.math.maxInt(usize);
    return n << 20;
}

/// Host copies of prompt snapshots. `TF_INKLING2_KV_HOST=0` keeps them on the device.
pub fn hostSnapshots() bool {
    const raw = std.c.getenv("TF_INKLING2_KV_HOST") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

test "a byte span names each grain it overlaps" {
    const grain: usize = 8;
    var seen: [4]bool = .{ false, false, false, false };
    var pos: usize = 1;
    const end: usize = 10;
    while (pos < end) {
        const idx = pos / grain;
        seen[idx] = true;
        pos = (idx + 1) * grain;
    }
    try std.testing.expect(seen[0] and seen[1] and !seen[2]);
}
