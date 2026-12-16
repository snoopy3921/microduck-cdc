// Mục "Theo người" trong menu Studio: mở trang nhận diện (~/follow, cổng 8090) ngay trong app.
// __TOKEN__ được build-overlay.py thay bằng mã trong ~/follow/token.
// Đóng bảng = gỡ iframe, trang mất "nhịp tim" nên robot tự dừng đi theo sau 3 giây.
(() => {
  if (window.top !== window) return;
  const token = "__TOKEN__";
  if (token.startsWith("__")) return;          // chưa cài ~/follow trên vịt: không hiện mục nào
  const url = `http://${location.hostname}:8090/${token}/`;
  let panel = null;
  // khi bang mo: an khung camera cua Studio ben duoi -> Studio tu ngat luong video thu hai
  const hide = document.createElement("style");
  hide.textContent = ".follow-panel-open .inline-camera{display:none!important}";
  document.head.append(hide);

  function close() {
    if (!panel) return;
    // gửi DỪNG trước khi gỡ trang (không cần đọc câu trả lời)
    fetch(url + "halt", { method: "POST", mode: "no-cors" }).catch(() => {});
    panel.remove();
    panel = null;
    document.documentElement.classList.remove("follow-panel-open");
  }

  function open() {
    if (panel) return;
    panel = document.createElement("div");
    panel.style.cssText = "position:fixed;top:0;right:0;bottom:0;width:min(440px,100vw);z-index:2147483001;" +
      "display:flex;flex-direction:column;background:#111;box-shadow:-4px 0 16px #0008";
    const bar = document.createElement("button");
    bar.type = "button";
    bar.textContent = "✕ Đóng (dừng đi theo)";
    bar.style.cssText = "border:0;padding:10px;background:#333;color:#fff;font:14px system-ui,sans-serif;cursor:pointer";
    bar.onclick = close;
    const frame = document.createElement("iframe");
    frame.src = url;
    frame.title = "Theo người";
    frame.style.cssText = "flex:1;border:0;width:100%";
    panel.append(bar, frame);
    document.body.append(panel);
    document.documentElement.classList.add("follow-panel-open");
  }
  window.microduckFollow = { open };            // mục "Theo người" trong menu (app.js) gọi cái này
})();
