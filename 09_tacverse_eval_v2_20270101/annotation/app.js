(async () => {
  "use strict";
  const $ = id => document.getElementById(id);
  const {frames, labels, meta, blank, validate, pack, compare, csv} = Annotation;
  const W = meta.width, H = meta.height;
  const stages = [1, 1.5, 2, 3, 4, 6, 8];
  const canvas = $("image");
  const pictures = new Map();
  const files = {A: null, B: null};
  let rows = blank(), index = 0, review = false, hidden = false, dirty = false, comparison = null;
  let level = 0, u = 0, v = 0, drag = null;
  const zoom = () => stages[level];
  const clamp = (x, max) => Math.max(0, Math.min(x, max));
  const fmt = d => d === null ? "—" : d.toFixed(2);
  const point = r => "(" + fmt(r.x) + ", " + fmt(r.y) + ")";
  const describe = r => r.status === "visible" ? "可见 " + point(r) : labels[r.status];
  const notice = (text = "") => {
    $("notice").hidden = !text;
    $("notice").textContent = text;
  };

  try {
    if (!Array.isArray(window.FRAMES) || window.FRAMES.length !== frames.length + 1) throw Error("原图数量不符。");
    for (const {frame, src} of window.FRAMES) {
      if (pictures.has(frame) || (frame !== 0 && !frames.includes(frame)) || !/^data:image\//.test(src)) throw Error("帧号或图像格式有误。");
      const img = new Image();
      img.src = src;
      pictures.set(frame, img);
    }
    await Promise.all([...pictures].map(async ([frame, img]) => {
      await img.decode();
      if (img.naturalWidth !== W || img.naturalHeight !== H) throw Error("第 " + frame + " 帧尺寸有误。");
    }));
  } catch (error) {
    $("warning").textContent = "请确认同目录下有完整的 frames.js，再重新打开网页。" + error.message;
    return;
  }
  const gapWarning = "参考视频尚未加载。仅看静态原图会跳过第 1–1387 帧。可展开视频核对点 71，无法确认时请选择“身份不确定”。";
  $("warning").textContent = gapWarning;
  $("footer").textContent = "两位标注员请先独立完成并导出，再进行双人复核。结果只反映人工判断和一致程度，未经裁决的记录不能当作真值。页面离线运行，不自动保存。";
  $("ready").hidden = false;

  function cross(ctx, x, y, color) {
    ctx.save();
    ctx.translate(x, y);
    ctx.beginPath();
    for (let i = 0; i < 4; i++) {
      ctx.moveTo(3, 0);
      ctx.lineTo(12, 0);
      ctx.rotate(Math.PI / 2);
    }
    ctx.strokeStyle = "#122a3c";
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  }
  const fixed = $("fixed").getContext("2d");
  fixed.scale(2, 2);
  fixed.drawImage(pictures.get(0), 0, 0);
  cross(fixed, meta.anchor.x + .5, meta.anchor.y + .5, "#ffe875");

  // 视频只提供连续视觉线索，与目标帧标注、坐标和导出内容相互独立。
  $("videoAnchor").getContext("2d").drawImage($("fixed"), 0, 0);
  const {videoClock} = Annotation;
  const video = $("video"), panel = $("context"), tools = $("videoTools");
  const estimate = () => videoClock.frame(video.currentTime);
  function showVideoTime() {
    if (tools.disabled) return;
    const f = estimate();
    $("videoTime").textContent = (video.seeking ? "定位中，" : "") + "约第 " + f + " 帧　/　" + videoClock.last;
    $("videoBack").disabled = f === 0;
    $("videoNext").disabled = f === videoClock.last;
  }
  function jump(frame) {
    if (tools.disabled) return;
    video.pause();
    video.currentTime = videoClock.time(clamp(frame, videoClock.last));
    showVideoTime();
  }
  function videoUnavailable(reason) {
    tools.disabled = true;
    video.pause();
    video.hidden = true;
    $("videoTime").textContent = "";
    $("videoStatus").textContent = reason + "请检查同目录的 context.mp4 或更换支持该视频格式的浏览器。";
    $("warning").textContent = "参考视频不可用。静态原图跳过第 1–1387 帧，无法确认黑点身份时请选择“身份不确定”。";
  }
  panel.ontoggle = () => {
    if (!panel.open) {
      video.pause();
    } else if (!video.hasAttribute("src") || video.error) {
      $("videoStatus").textContent = "正在加载本地参考视频…";
      video.hidden = false;
      video.preload = "auto";
      video.src = "./context.mp4";
    }
  };
  video.onerror = () => videoUnavailable("视频加载失败。");
  video.onloadeddata = () => {
    if (video.videoWidth !== W || video.videoHeight !== H) {
      videoUnavailable("视频尺寸与标注图像不符。");
      return;
    }
    if (!Number.isFinite(video.duration) || Math.abs(video.duration - videoClock.duration) > .5 / videoClock.fps) {
      videoUnavailable("视频时长与预期的 70.4 秒不符。");
      return;
    }
    tools.disabled = false;
    $("warning").textContent = "参考视频已加载。静态原图从第 0 帧跳到第 1388 帧，请结合视频核对点 71，无法确认时请选择“身份不确定”。";
    $("videoStatus").textContent = "已加载无叠加视频。播放、跳转和逐帧查看都不会修改标注。";
    showVideoTime();
  };
  video.ontimeupdate = video.onseeking = video.onseeked = showVideoTime;
  $("seekForm").onsubmit = e => {
    e.preventDefault();
    jump($("videoFrame").valueAsNumber);
  };
  $("videoBack").onclick = () => jump(estimate() - 1);
  $("videoNext").onclick = () => jump(estimate() + 1);
  $("videoStart").onclick = () => jump(0);
  $("videoTarget").onclick = () => jump(frames[index]);

  function draw() {
    const ctx = canvas.getContext("2d");
    const z = zoom();
    const width = canvas.clientWidth;
    const scale = width / W;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = z < 4;
    ctx.drawImage(pictures.get(frames[index]), u, v, W / z, H / z, 0, 0, canvas.width, canvas.height);
    if (hidden || !width) return;
    ctx.scale(canvas.width / width, canvas.width / width);
    const mark = (r, color) => {
      if (r.status !== "visible") return;
      cross(ctx, (r.x + .5 - u) * z * scale, (r.y + .5 - v) * z * scale, color);
    };
    if (!review) mark(rows[index], "#ffe875");
    if (review && comparison) {
      mark(files.A.rows[index], "#55ffe1");
      mark(files.B.rows[index], "#ff9950");
    }
  }

  function view(du, dv) {
    u = clamp(du, W - W / zoom());
    v = clamp(dv, H - H / zoom());
    $("ratio").textContent = zoom() + "×";
    $("in").disabled = level === stages.length - 1;
    $("out").disabled = level === 0;
    draw();
  }
  function changeZoom(delta, a = .5, b = .5) {
    const prev = zoom();
    level = clamp(level + delta, stages.length - 1);
    const shift = 1 / prev - 1 / zoom();
    view(u + a * W * shift, v + b * H * shift);
  }
  $("in").onclick = () => changeZoom(1);
  $("out").onclick = () => changeZoom(-1);
  $("fit").onclick = () => {level = 0; view(0, 0);};
  $("hide").onclick = () => {
    hidden = !hidden;
    $("hide").setAttribute("aria-pressed", String(hidden));
    $("hide").textContent = hidden ? "显示标记" : "隐藏标记";
    draw();
  };
  window.addEventListener("resize", draw);

  const buttons = frames.map((f, i) => {
    const button = document.createElement("button");
    button.textContent = f;
    button.onclick = () => go(i);
    $("frames").append(button);
    return button;
  });
  function update() {
    $("current").textContent = "第 " + frames[index] + " 帧";
    $("videoTarget").textContent = "到标注帧 " + frames[index];
    $("prev").disabled = !index;
    $("next").disabled = index === frames.length - 1;
    $("gap").textContent = index ? "与前帧相隔 1 帧" : "与起始帧相隔 1388 帧";
    const count = rows.filter(r => r.status !== "missing").length;
    $("progress").textContent = review ? "双人复核 · 只读" : "已判断 " + count + " / " + rows.length + " 帧";
    buttons.forEach((button, i) => {
      button.setAttribute("aria-current", String(i === index));
      button.dataset.status = review ? "" : rows[i].status;
      button.title = review ? "" : describe(rows[i]);
    });
    const r = rows[index];
    $("state").textContent = labels[r.status];
    $("x").value = r.x ?? "";
    $("y").value = r.y ?? "";
    for (const name of ["A", "B"]) {
      $("name" + name).textContent = files[name]?.operator || "未加载";
      $("detail" + name).textContent = name + "　" + (comparison ? describe(files[name].rows[index]) : "等待两份文件");
    }
    $("distance").textContent = comparison ? "两点距离　" + fmt(comparison.rows[index].distance_px) + " px" : "";
    draw();
  }
  function go(i) {
    drag = null;
    index = clamp(i, frames.length - 1);
    update();
    const bar = $("frames"), btn = buttons[index];
    const left = btn.getBoundingClientRect().left - bar.getBoundingClientRect().left;
    if (left < 0 || left + btn.offsetWidth > bar.clientWidth) bar.scrollLeft += left - bar.clientWidth / 2;
  }

  function set(status, x = null, y = null) {
    if (review) return;
    if (status === "visible") {
      x = +clamp(x, W - 1).toFixed(2);
      y = +clamp(y, H - 1).toFixed(2);
    }
    rows[index] = {frame: frames[index], status, x, y};
    dirty = true;
    notice();
    update();
  }
  $("position").onsubmit = e => {
    e.preventDefault();
    set("visible", $("x").valueAsNumber, $("y").valueAsNumber);
    canvas.focus({preventScroll: true});
  };
  $("occluded").onclick = () => set("occluded");
  $("uncertain").onclick = () => set("uncertain");
  $("clear").onclick = () => set("missing");
  $("prev").onclick = () => go(index - 1);
  $("next").onclick = () => go(index + 1);
  $("operator").oninput = () => {dirty = true;};
  function relative(e) {
    const rect = canvas.getBoundingClientRect();
    return [(e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height];
  }
  // 画布坐标从图像边缘起算，减去半像素后得到以像素中心为原点的坐标。
  function locationOf(e) {
    const [a, b] = relative(e);
    return [clamp(u + a * W / zoom() - .5, W - 1), clamp(v + b * H / zoom() - .5, H - 1)];
  }
  canvas.onwheel = e => {
    e.preventDefault();
    if (!drag) changeZoom(-Math.sign(e.deltaY), ...relative(e));
  };
  canvas.onpointerdown = e => {
    if (e.button !== 0 || !e.isPrimary) return;
    canvas.setPointerCapture(e.pointerId);
    drag = {id: e.pointerId, x: e.clientX, y: e.clientY, u, v, moved: false};
  };
  canvas.onpointermove = e => {
    if (drag && drag.id === e.pointerId) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.hypot(dx, dy) > 3) drag.moved = true;
      if (drag.moved) view(drag.u - dx * W / canvas.clientWidth / zoom(), drag.v - dy * H / canvas.clientHeight / zoom());
    }
    $("cursor").textContent = "像素坐标　" + locationOf(e).map(fmt).join(", ");
  };
  canvas.onpointerup = e => {
    if (drag?.id !== e.pointerId) return;
    if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) <= 3) set("visible", ...locationOf(e));
    drag = null;
  };
  canvas.onpointercancel = () => {drag = null;};
  canvas.onpointerleave = () => {$("cursor").textContent = "指向图像查看像素坐标";};
  document.addEventListener("keydown", e => {
    if (panel.contains(e.target) || e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
    const key = e.key.toLowerCase();
    const buttons = {j: "prev", k: "next", "-": "out", "+": "in", "=": "in"};
    if (!review) Object.assign(buttons, {o: "occluded", u: "uncertain", delete: "clear"});
    if (Object.hasOwn(buttons, key)) {
      e.preventDefault();
      $(buttons[key]).click();
      return;
    }
    const r = rows[index];
    if (review || r.status !== "visible") return;
    const dirs = {arrowup: [0,-1], arrowdown: [0,1], arrowleft: [-1,0], arrowright: [1,0]};
    if (!Object.hasOwn(dirs, key)) return;
    e.preventDefault();
    const [dx, dy] = dirs[key], step = e.shiftKey ? 1 : .25;
    set("visible", r.x + dx * step, r.y + dy * step);
  });

  function renderReview() {
    $("saveCsv").disabled = $("saveJson").disabled = !comparison;
    $("summary").hidden = $("results").hidden = !review || !comparison;
    $("rows").replaceChildren();
    if (!comparison || !review) return;
    const s = comparison.summary;
    $("summary").textContent = "两人均已判断 " + s.paired + " / 20 帧，其中状态相同 " + s.agreed +
      " 帧。两人均标为可见 " + s.both_visible + " 帧，距离均值 " + fmt(s.mean_px) + " px，中位数 " + fmt(s.median_px) + " px。";
    comparison.rows.forEach((r, i) => {
      const tr = $("rows").insertRow();
      const button = document.createElement("button");
      button.textContent = r.frame;
      button.onclick = () => {go(i); canvas.scrollIntoView({block: "center"});};
      tr.insertCell().append(button);
      if (r.agree === false) tr.className = "disagreement";
      tr.insertCell().textContent = describe(files.A.rows[i]);
      tr.insertCell().textContent = describe(files.B.rows[i]);
      tr.insertCell().textContent = r.agree === null ? "缺标" : r.agree ? "是" : "否";
      tr.insertCell().textContent = fmt(r.distance_px);
    });
  }
  function mode(isReview) {
    review = isReview;
    $("annotate").setAttribute("aria-pressed", String(!review));
    $("review").setAttribute("aria-pressed", String(review));
    $("manual").hidden = $("actions").hidden = $("fine").hidden = review;
    $("joint").hidden = $("pairs").hidden = !review;
    canvas.classList.toggle("readonly", review);
    notice();
    renderReview();
    update();
  }
  $("annotate").onclick = () => mode(false);
  $("review").onclick = () => mode(true);

  for (const [button, input, name] of [["loadMine", "mine", null], ["loadA", "fileA", "A"], ["loadB", "fileB", "B"]]) {
    $(button).onclick = () => $(input).click();
    $(input).onchange = async () => {
      const file = $(input).files[0];
      $(input).value = "";
      if (!file) return;
      try {
        if (file.size > 100000) throw Error("文件过大，请加载本页面导出的标注 JSON。");
        const data = validate(JSON.parse(await file.text()));
        if (name) {
          const next = {...files, [name]: data};
          comparison = next.A && next.B ? compare(next.A, next.B) : null;
          files[name] = data;
          renderReview();
        } else {
          if (dirty && !confirm("将替换尚未导出的独立标注，继续吗？")) return;
          $("operator").value = data.operator;
          rows = data.rows;
          dirty = false;
          go(Math.max(0, rows.findIndex(r => r.status === "missing")));
        }
        notice();
        update();
      } catch (error) {
        notice("加载失败，保留原有记录。" + (error instanceof SyntaxError ? "文件不是有效的 JSON。" : error.message));
      }
    };
  }

  function save(filename, data) {
    const type = typeof data === "string" ? "text/csv;charset=utf-8" : "application/json";
    const blob = new Blob([typeof data === "string" ? data : JSON.stringify(data, null, 2)], {type});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  }
  $("download").onclick = () => {
    try {
      const data = pack($("operator").value, rows);
      save("03-71-" + data.operator.replace(/[^\p{L}\p{N}_-]/gu, "_") + ".json", data);
      dirty = false;
      notice();
    } catch (error) { notice(error.message); }
  };
  $("saveCsv").onclick = () => save("03-71-agreement.csv", csv(comparison));
  $("saveJson").onclick = () => save("03-71-agreement.json", comparison);
  window.addEventListener("beforeunload", e => {
    if (dirty) {e.preventDefault(); e.returnValue = true;}
  });
  view(0, 0);
  update();
})();
