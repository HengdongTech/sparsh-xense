// 只描述人工标注及两份结果的一致性，不自动生成或裁决黑点身份。
(() => {
  "use strict";
  const frames = Array.from({length: 20}, (_, i) => 1388 + i);
  const task = {
    sample: "03", marker: 71, width: 240, height: 320,
    convention: "xy_zero_based_pixel_center"
  };
  const meta = {...task, anchor: {frame: 0, x: 90.09, y: 184.05}};
  const labels = {visible: "可见", occluded: "遮挡或不可见", uncertain: "身份不确定", missing: "未标注"};
  const schema = "tacverse-manual-v1";
  const blank = () => frames.map(frame => ({frame, status: "missing", x: null, y: null}));
  const match = (a, b) => a && Object.keys(b).every(key => a[key] === b[key]);

  // 跳到帧显示区间的中点，避免恰好落在两个时间区间的边界。
  const fps = 20, last = frames.at(-1);
  const videoClock = {
    fps, last, duration: (last + 1) / fps,
    time(frame) {
      if (!Number.isInteger(frame) || frame < 0 || frame > last) throw Error("视频帧号应为 0 至 1407 的整数。");
      return (frame + .5) / fps;
    },
    frame(seconds) {
      return Math.max(0, Math.min(last, Math.floor(seconds * fps)));
    }
  };

  function validate(document) {
    if (!match(document, {schema, ...task}) ||
        !match(document.anchor, meta.anchor)) {
      throw Error("文件格式、帧尺寸、标记点或起点与当前任务不符。请选择标注 JSON。");
    }
    const {operator, rows} = document;
    if (typeof operator !== "string" || !operator.trim() || operator.length > 36) {
      throw Error("请填写 1–36 字的标注员代号。");
    }
    if (!Array.isArray(rows) || rows.length !== frames.length) throw Error("需包含全部 20 帧，尚未标注的帧用 missing 表示。");
    const checked = rows.map((row, i) => {
      if (!row || row.frame !== frames[i] || typeof row.status !== "string" || !Object.hasOwn(labels, row.status)) {
        throw Error("帧号、排序或状态错误，应为第 " + frames[i] + " 帧。");
      }
      const {frame, status, x, y} = row;
      if (status === "visible") {
        if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 239 || y < 0 || y > 319) {
          throw Error("第 " + frame + " 帧坐标无效或超出图像范围。");
        }
      } else if (x !== null || y !== null) throw Error("第 " + frame + " 帧未标为可见，应清空坐标。");
      return {frame, status, x, y};
    });
    return {schema, ...meta, operator: operator.trim(), rows: checked};
  }
  function pack(operator, rows) {
    return validate({schema, ...meta, operator, rows});
  }
  function compare(a, b) {
    if (a.operator.toLowerCase() === b.operator.toLowerCase()) throw Error("两份标注员代号相同。请加载独立标注员的文件。");
    const rows = a.rows.map((left, i) => {
      const right = b.rows[i];
      const missing = left.status === "missing" || right.status === "missing";
      const bothVisible = left.status === "visible" && right.status === "visible";
      return {
        frame: left.frame, status_a: left.status, x_a: left.x, y_a: left.y,
        status_b: right.status, x_b: right.x, y_b: right.y,
        agree: missing ? null : left.status === right.status,
        distance_px: bothVisible ? Math.hypot(left.x - right.x, left.y - right.y) : null
      };
    });
    const distances = rows.map(r => r.distance_px).filter(Number.isFinite).sort((a, b) => a - b);
    const n = distances.length;
    const summary = {
      paired: rows.filter(r => r.agree !== null).length,
      agreed: rows.filter(r => r.agree).length, both_visible: n,
      mean_px: n ? distances.reduce((s, d) => s + d, 0) / n : null,
      median_px: n ? (distances[Math.floor((n - 1) / 2)] + distances[Math.floor(n / 2)]) / 2 : null
    };
    return {schema: "tacverse-agreement-v1", ...meta, operator_a: a.operator, operator_b: b.operator, summary, rows};
  }
  // 用户填写的代号只保存在 JSON 中。CSV 各列只含固定字段、状态枚举、布尔值和数值。
  function csv(report) {
    const keys = Object.keys(report.rows[0]);
    return "\uFEFF" + [keys, ...report.rows.map(row => keys.map(key => row[key]))].map(r => r.join(",")).join("\r\n") + "\r\n";
  }
  globalThis.Annotation = {videoClock, meta, frames, labels, blank, validate, pack, compare, csv};
})();
