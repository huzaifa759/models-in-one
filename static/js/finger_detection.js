/** Live finger counting: capture webcam frames, POST to the server, draw boxes + counts. */
(function () {
    const CAPTURE_MAX_SIDE = 640;
    const JPEG_QUALITY = 0.8;
    const MIN_INTERVAL_MS = 300;

    const app = document.getElementById("finger-app");
    const video = document.getElementById("live-video");
    const stack = document.getElementById("live-stack");
    const overlay = document.getElementById("overlay-canvas");
    const capture = document.getElementById("capture-canvas");
    const btnStart = document.getElementById("btn-start");
    const btnStop = document.getElementById("btn-stop");
    const statusEl = document.getElementById("live-status");
    const countBox = document.getElementById("count-box");
    const totalEl = document.getElementById("finger-total");
    const handList = document.getElementById("hand-list");

    if (!app || !video || !overlay || !capture) return;

    const detectUrl = app.dataset.detectUrl;
    const csrfInput = app.querySelector("input[name=csrfmiddlewaretoken]");
    const csrfToken = csrfInput ? csrfInput.value : "";

    const BOX_COLORS = ["#2c5f2d", "#2980b9", "#e67e22", "#8e44ad"];

    let mediaStream = null;
    let running = false;
    let loopTimer = null;

    function setStatus(text) {
        if (statusEl) statusEl.textContent = text;
    }

    async function applyWidestZoom(stream) {
        const track = stream.getVideoTracks()[0];
        if (!track || !track.getCapabilities) return;
        const caps = track.getCapabilities();
        if (!caps.zoom) return;
        try {
            await track.applyConstraints({ advanced: [{ zoom: caps.zoom.min }] });
        } catch (e) {
            /* device may reject zoom change */
        }
    }

    function stopCamera() {
        running = false;
        if (loopTimer) {
            clearTimeout(loopTimer);
            loopTimer = null;
        }
        if (mediaStream) {
            mediaStream.getTracks().forEach(function (t) { t.stop(); });
            mediaStream = null;
        }
        video.srcObject = null;
        stack.hidden = true;
        countBox.hidden = true;
        btnStop.hidden = true;
        btnStart.hidden = false;
        setStatus("Camera is off. Tap Start camera to begin live detection.");
    }

    async function startCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            setStatus("Camera API not available. Open this page over HTTPS (e.g. localtunnel) or use a desktop browser.");
            return;
        }

        setStatus("Opening camera…");
        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {
                    facingMode: { ideal: "user" },
                    width: { ideal: 1280, max: 1280 },
                    height: { ideal: 720, max: 720 },
                },
            });
        } catch (err) {
            setStatus("Could not open camera (" + (err && err.name) + "). Allow camera permission and try again.");
            return;
        }

        await applyWidestZoom(mediaStream);

        video.srcObject = mediaStream;
        stack.hidden = false;
        countBox.hidden = false;
        btnStart.hidden = true;
        btnStop.hidden = false;

        try {
            await video.play();
        } catch (e) {
            /* autoplay may require user gesture; already in one */
        }

        running = true;
        setStatus("Detecting… show a hand with 0–5 fingers raised.");
        scheduleNextFrame(0);
    }

    function scheduleNextFrame(delay) {
        if (!running) return;
        loopTimer = setTimeout(processFrame, delay);
    }

    function captureFrameBlob() {
        return new Promise(function (resolve) {
            const vw = video.videoWidth;
            const vh = video.videoHeight;
            if (!vw || !vh) {
                resolve(null);
                return;
            }
            const scale = Math.min(1, CAPTURE_MAX_SIDE / Math.max(vw, vh));
            capture.width = Math.max(1, Math.round(vw * scale));
            capture.height = Math.max(1, Math.round(vh * scale));
            capture.getContext("2d").drawImage(video, 0, 0, capture.width, capture.height);
            capture.toBlob(function (blob) { resolve(blob); }, "image/jpeg", JPEG_QUALITY);
        });
    }

    async function processFrame() {
        if (!running) return;
        const started = Date.now();

        try {
            const blob = await captureFrameBlob();
            if (!blob) {
                scheduleNextFrame(MIN_INTERVAL_MS);
                return;
            }

            const formData = new FormData();
            formData.append("frame", blob, "frame.jpg");

            const resp = await fetch(detectUrl, {
                method: "POST",
                headers: { "X-CSRFToken": csrfToken },
                body: formData,
            });

            if (!resp.ok) {
                const data = await resp.json().catch(function () { return {}; });
                setStatus(data.error || "Detection request failed (" + resp.status + ").");
                scheduleNextFrame(1500);
                return;
            }

            const data = await resp.json();
            if (running) {
                drawDetections(data);
                updateCounts(data);
                setStatus(data.hands.length
                    ? "Detecting… " + data.hands.length + " hand" + (data.hands.length > 1 ? "s" : "") + " found."
                    : "Detecting… show a hand with 0–5 fingers raised.");
            }
        } catch (e) {
            setStatus("Connection problem — retrying…");
            scheduleNextFrame(1500);
            return;
        }

        const elapsed = Date.now() - started;
        scheduleNextFrame(Math.max(0, MIN_INTERVAL_MS - elapsed));
    }

    function drawDetections(data) {
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        if (!vw || !vh) return;

        overlay.width = vw;
        overlay.height = vh;
        const ctx = overlay.getContext("2d");
        ctx.clearRect(0, 0, vw, vh);

        const fontSize = Math.max(16, Math.round(vh / 24));
        ctx.font = "bold " + fontSize + "px Georgia, serif";
        ctx.textBaseline = "bottom";
        ctx.lineJoin = "round";

        data.hands.forEach(function (hand, index) {
            const color = BOX_COLORS[index % BOX_COLORS.length];
            const x = hand.box[0] * vw;
            const y = hand.box[1] * vh;
            const w = (hand.box[2] - hand.box[0]) * vw;
            const h = (hand.box[3] - hand.box[1]) * vh;

            ctx.strokeStyle = color;
            ctx.lineWidth = Math.max(3, Math.round(vh / 200));
            ctx.strokeRect(x, y, w, h);

            const label = hand.fingers + " " + (hand.fingers === 1 ? "finger" : "fingers");
            const textY = y - 6 > fontSize ? y - 6 : y + h + fontSize + 6;
            ctx.lineWidth = 4;
            ctx.strokeStyle = "#ffffff";
            ctx.strokeText(label, x, textY);
            ctx.fillStyle = color;
            ctx.fillText(label, x, textY);
        });
    }

    function updateCounts(data) {
        totalEl.textContent = data.total_fingers;
        handList.innerHTML = "";
        data.hands.forEach(function (hand, index) {
            const color = BOX_COLORS[index % BOX_COLORS.length];
            const li = document.createElement("li");
            const badge = document.createElement("span");
            badge.className = "detection-badge";
            badge.style.borderColor = color;
            badge.style.color = color;
            badge.textContent = "Hand " + (index + 1) + ": " + hand.fingers + " (" + hand.confidence + "%)";
            li.appendChild(badge);
            handList.appendChild(li);
        });
    }

    btnStart.addEventListener("click", startCamera);
    btnStop.addEventListener("click", stopCamera);
    window.addEventListener("pagehide", stopCamera);
})();
