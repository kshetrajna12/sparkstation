// Called under the metrics lock. Use monotonic seconds and count committed
// tokens, including speculative accepts, only once across all chat lanes.
const std = @import("std");
const Seconds = @This();
second: i96 = -1,
current: u64 = 0,
previous: u64 = 0,

pub fn add(s: *Seconds, ns: i96, tokens: u64) void {
    const now = @divFloor(ns, std.time.ns_per_s);
    if (now > s.second) {
        s.previous = if (now == s.second + 1) s.current else 0;
        s.current = 0;
        s.second = now;
    }
    s.current += tokens;
}

pub fn read(s: Seconds, ns: i96) u64 {
    const now = @divFloor(ns, std.time.ns_per_s);
    if (now == s.second + 1) return s.current;
    return if (now == s.second) s.previous else 0;
}

test "bursts, concurrent commits, repeated scrapes and idle seconds" {
    var s: Seconds = .{};
    const sec = std.time.ns_per_s;
    try std.testing.expectEqual(0, s.read(0));
    for (0..4) |i| {
        const start = @as(i96, @intCast(i)) * sec;
        s.add(start, 50);
        s.add(start + sec - 1, 25);
        try std.testing.expectEqual(75, s.read(start + sec));
        try std.testing.expectEqual(75, s.read(start + sec + 1));
    }
    try std.testing.expectEqual(0, s.read(5 * sec));
    s.add(30 * sec, 9);
    try std.testing.expectEqual(0, s.read(30 * sec));
    try std.testing.expectEqual(9, s.read(31 * sec));
}
