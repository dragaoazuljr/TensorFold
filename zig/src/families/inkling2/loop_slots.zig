//! Contiguous slot-pool allocation and single/multi-stream input staging for Inkling 2 Mini.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const ops = @import("ops.zig");
const attention = @import("kernels.zig");
const engine = @import("loop_engine.zig");
const kv_pool = @import("kv_pool.zig");

const Model = engine.Model;
const Slot = engine.Slot;
const BatchSeg = engine.BatchSeg;
const max_slots = engine.max_slots;
const prompt_rows = engine.prompt_rows;
const window_rows = engine.window_rows;

fn initSlotSites(m: *Model, s: cuda.Stream, idx: usize) !void {
    const kv: usize = @as(usize, m.w.c.text.local.kv) * m.w.c.text.local.dim;
    var sites: [config.max_visits * 4]ops.RewindSite = undefined;
    m.slot = idx;
    for (0..m.w.p.n_visits) |v| for (0..4) |site| {
        const c = if (site < 2) kv else m.w.c.text.hidden;
        const hist = m.histOf(@intCast(v), site) - m.slots[idx].hist.ptr;
        sites[v * 4 + site] = .{ .state = m.convOf(@intCast(v), site), .hist = @intCast(hist), .backup = @intCast(m.backupOf(@intCast(v), site)), .c = @intCast(c) };
    };
    try m.upload(s, m.slots[idx].sites.ptr, std.mem.sliceAsBytes(sites[0 .. m.w.p.n_visits * 4]));
    if (m.round_hist) |rh| {
        if (m.slots[idx].round_sites == null) {
            m.slots[idx].round_sites = try cuda.DeviceBuffer.alloc(m.d, m.w.p.n_visits * 4 * @sizeOf(ops.RewindSite));
        }
        for (0..m.w.p.n_visits) |v| for (0..4) |site| {
            const c = if (site < 2) kv else m.w.c.text.hidden;
            const hist = m.roundHistOf(@intCast(v), site) - rh.ptr;
            sites[v * 4 + site] = .{ .state = m.convOf(@intCast(v), site), .hist = @intCast(hist), .backup = @intCast(m.backupOf(@intCast(v), site)), .c = @intCast(c) };
        };
        try m.upload(s, m.slots[idx].round_sites.?.ptr, std.mem.sliceAsBytes(sites[0 .. m.w.p.n_visits * 4]));
    }
    try m.reset(s);
}

/// Allocates slots until `n` exist (contiguous pool when `n > 1` so multi-stream attention/conv address by stride).
pub fn addSlots(m: *Model, s: cuda.Stream, n: usize) !void {
    if (n > max_slots) return error.TooManySlots;
    if (n <= m.n_slots) return;
    const keep = m.slot;
    defer m.slot = keep;
    const sizes = engine.slotAllocs(&m.layout, m.w);
    if (n > 1 and m.slot_pool == null and m.n_slots <= 1) {
        const opened = kv_pool.Pool.open(m.gpa, m.d, sizes[0], n, kv_pool.budgetFromEnv()) catch |err| blk: {
            std.log.warn("inkling kv pool unavailable ({s}); reserving each slot in full", .{@errorName(err)});
            break :blk null;
        };
        if (opened) |pool| {
            errdefer {
                pool.deinit();
                m.gpa.destroy(pool);
            }
            var rhist = try cuda.DeviceBuffer.alloc(m.d, engine.roundHistBytes(m.w));
            errdefer rhist.free();
            m.graphs.clear();
            m.round_hist = rhist;
            errdefer m.round_hist = null;
            if (m.n_slots == 1) {
                if (m.slots[0].owned_cache) m.slots[0].cache.free();
                m.slots[0].cache = .{ .d = m.d, .ptr = pool.va, .len = sizes[0], .borrowed = true };
                m.slots[0].owned_cache = false;
                try pool.mapFixed(s, &m.layout, &m.w.p, 0);
                try initSlotSites(m, s, 0);
            }
            m.kv_pool = pool;
            m.slot_pool = .{ .d = m.d, .ptr = pool.va, .len = pool.va_len, .borrowed = true };
            m.slot_stride = pool.stride;
        } else {
            const stride = std.mem.alignForward(usize, sizes[0], 256);
            var pool = try cuda.DeviceBuffer.alloc(m.d, n * stride);
            errdefer pool.free();
            var rhist = try cuda.DeviceBuffer.alloc(m.d, engine.roundHistBytes(m.w));
            errdefer rhist.free();
            m.graphs.clear();
            m.round_hist = rhist;
            errdefer m.round_hist = null;
            if (m.n_slots == 1) {
                if (m.slots[0].owned_cache) m.slots[0].cache.free();
                m.slots[0].cache = .{ .d = m.d, .ptr = pool.ptr, .len = sizes[0] };
                m.slots[0].owned_cache = false;
                try initSlotSites(m, s, 0);
            }
            m.slot_pool = pool;
            m.slot_stride = stride;
        }
    }
    while (m.n_slots < n) {
        const idx = m.n_slots;
        var slot = if (m.slot_pool) |pool| blk: {
            if ((idx + 1) * m.slot_stride <= pool.len) {
                var sites = try cuda.DeviceBuffer.alloc(m.d, sizes[1]);
                errdefer sites.free();
                var backup = try cuda.DeviceBuffer.alloc(m.d, sizes[2]);
                errdefer backup.free();
                var hist = try cuda.DeviceBuffer.alloc(m.d, sizes[3]);
                errdefer hist.free();
                if (m.kv_pool) |kp| try kp.mapFixed(s, &m.layout, &m.w.p, idx);
                break :blk Slot{ .cache = .{ .d = m.d, .ptr = pool.ptr + idx * m.slot_stride, .len = sizes[0], .borrowed = m.kv_pool != null }, .sites = sites, .backup = backup, .hist = hist, .owned_cache = false };
            }
            break :blk try m.newSlot();
        } else try m.newSlot();
        errdefer {
            slot.hist.free();
            slot.backup.free();
            if (slot.round_sites) |*rs| rs.free();
            slot.sites.free();
            if (slot.owned_cache) slot.cache.free();
        }
        m.slots[idx] = slot;
        try initSlotSites(m, s, idx);
        try s.synchronize();
        m.n_slots += 1;
    }
}

pub fn prepareInputs(m: *const Model, s: cuda.Stream, tokens: []const u32, p0: usize, hoist_tiles: bool) !u32 {
    const c = m.w.c.text;
    const rows = tokens.len;
    var ids: [prompt_rows]i32 = undefined;
    var pos: [prompt_rows]i32 = undefined;
    var seg_of: [prompt_rows]i32 = @splat(0);
    for (tokens, 0..) |token, i| {
        ids[i] = @intCast(token);
        pos[i] = @intCast(p0 + i);
    }
    try m.upload(s, m.s.ids, std.mem.sliceAsBytes(ids[0..rows]));
    try m.upload(s, m.s.pos, std.mem.sliceAsBytes(pos[0..rows]));
    try m.upload(s, m.s.seg_of, std.mem.sliceAsBytes(seg_of[0..rows]));
    const seg: attention.Seg = .{ .row0 = 0, .n = @intCast(rows), .p0 = @intCast(p0), .off = 0 };
    try m.upload(s, m.s.segs, std.mem.asBytes(&seg));
    if (!hoist_tiles) return 0;
    var tiles_buf: [256]attention.Tile = undefined;
    const n_tiles = try attention.tiles(&.{seg}, c.local.q / c.local.kv, &tiles_buf);
    try m.upload(s, m.s.tiles, std.mem.sliceAsBytes(tiles_buf[0..n_tiles]));
    return @intCast(n_tiles);
}

pub fn prepareBatchInputs(m: *const Model, s: cuda.Stream, batch: []const BatchSeg) !u32 {
    const c = m.w.c.text;
    var ids: [window_rows]i32 = undefined;
    var pos: [window_rows]i32 = undefined;
    var seg_of: [window_rows]i32 = undefined;
    var segs: [max_slots]attention.Seg = undefined;
    var csegs: [max_slots][4]i32 = undefined;
    var row0: usize = 0;
    for (batch, 0..) |bs, si| {
        const n = bs.tokens.len;
        for (bs.tokens, 0..) |tok, j| {
            ids[row0 + j] = @intCast(tok);
            pos[row0 + j] = @intCast(bs.p0 + j);
            seg_of[row0 + j] = @intCast(si);
        }
        segs[si] = .{ .row0 = @intCast(row0), .n = @intCast(n), .p0 = @intCast(bs.p0), .off = @intCast(bs.slot * (m.slot_stride / 2)) };
        csegs[si] = .{ @intCast(row0), @intCast(n), @intCast(bs.slot), 0 };
        row0 += n;
    }
    try m.upload(s, m.s.ids, std.mem.sliceAsBytes(ids[0..row0]));
    try m.upload(s, m.s.pos, std.mem.sliceAsBytes(pos[0..row0]));
    try m.upload(s, m.s.seg_of, std.mem.sliceAsBytes(seg_of[0..row0]));
    try m.upload(s, m.s.segs, std.mem.sliceAsBytes(segs[0..batch.len]));
    try m.upload(s, m.s.conv_segs, std.mem.sliceAsBytes(csegs[0..batch.len]));
    var tiles_buf: [256]attention.Tile = undefined;
    const n_tiles = try attention.tiles(segs[0..batch.len], c.local.q / c.local.kv, &tiles_buf);
    try m.upload(s, m.s.tiles, std.mem.sliceAsBytes(tiles_buf[0..n_tiles]));
    return @intCast(n_tiles);
}

/// Map the global rows these slots are about to read, parking a slot that is not in the call when the budget is full.
pub fn ensure(m: *Model, s: cuda.Stream, slots: []const usize, upto: []const u32) !void {
    const pool = m.kv_pool orelse return;
    const before = pool.parks;
    try pool.touch(s, &m.layout, &m.w.p, m.kv_int8, slots, upto);
    if (pool.parks != before) m.graphs.clear();
}
