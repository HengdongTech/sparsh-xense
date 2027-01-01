// 使用构造数据检查一致性统计和导入校验，不产生人工标注文件。
const test = require("node:test");
const assert = require("node:assert/strict");
require("./logic.js");
const {blank, pack, validate, compare, csv} = Annotation;
const visible = (x, y) => ({status: "visible", x, y});

test("所有目标帧从未标注开始，起点不计入分母", () => {
  const r = blank();
  assert.equal(r.length, 20);
  assert.deepEqual(r.map(a => a.frame), Array.from({length: 20}, (_, i) => i + 1388));
  assert.ok(r.every(a => a.status === "missing" && a.x === null && a.y === null));
  const s = compare(pack("甲", r), pack("乙", r));
  assert.deepEqual(s.summary, {paired: 0, agreed: 0, both_visible: 0, mean_px: null, median_px: null});
  assert.ok(s.rows.every(a => a.agree === null && a.distance_px === null));
});

test("状态一致率和距离使用不同分母，零距离计入统计", () => {
  const a = blank(), b = blank();
  for (const rows of [a, b]) {
    Object.assign(rows[0], visible(0, 0));
    Object.assign(rows[1], visible(20.5, 31));
    rows[2].status = "occluded";
    rows[3].status = "uncertain";
  }
  Object.assign(b[0], visible(3, 4));
  Object.assign(b[3], visible(35, 26));
  Object.assign(a[4], visible(1, 1));
  const c = compare(pack("甲", a), pack("乙", b));
  assert.deepEqual(c.summary, {paired: 4, agreed: 3, both_visible: 2, mean_px: 2.5, median_px: 2.5});
  assert.equal(c.rows[2].distance_px, null);
  assert.equal(c.rows[3].agree, false);
  assert.equal(c.rows[4].agree, null);
  assert.equal(csv(c).trim().split("\r\n").length, 21);
  assert.ok(csv(c).includes("1388,visible,0,0,visible,3,4,true,5"));
});

test("拒绝不相干任务、重复帧、非法状态及坐标、同一代号", () => {
  const input = pack(" A ", blank());
  assert.deepEqual(validate(JSON.parse(JSON.stringify(input))), input);
  for (const change of [
    d => {d.operator = "";}, d => {d.marker++;}, d => {d.sample = "04";},
    d => {d.anchor.x = 0;}, d => {d.rows.pop();}, d => {d.rows[0].frame++;},
    d => {d.rows[0].status = "other";}, d => {d.rows[1].x = 20;},
    d => Object.assign(d.rows[0], visible(240, 0)),
    d => Object.assign(d.rows[0], visible(0, -1)),
    d => Object.assign(d.rows[0], visible("3", 5))
  ]) {
    const ref = structuredClone(input);
    change(ref);
    assert.throws(() => validate(ref));
  }
  assert.throws(() => compare(input, pack("a", blank())));
});

test("参考视频只提供帧号和时间的换算，标注范围仍限最后 20 帧", () => {
  const {videoClock: c, frames} = Annotation;
  assert.equal(c.duration, 70.4);
  assert.equal(c.time(0), .025);
  assert.equal(c.time(1407), 70.375);
  for (let f = 0; f <= 1407; f++) assert.equal(c.frame(c.time(f)), f);
  assert.equal(c.frame(c.duration), 1407);
  assert.equal(c.frame(-.01), 0);
  for (const invalid of [-1, 2.5, NaN, 1408]) assert.throws(() => c.time(invalid));
  assert.deepEqual(frames, blank().map(r => r.frame));
  assert.equal(frames[0], 1388);
});
