/** Live theft detection: MediaPipe hands (browser) + YOLO objects (server). */
(function () {
    const CAPTURE_MAX_SIDE = 640;
    const JPEG_QUALITY = 0.8;
    const MIN_INTERVAL_MS = 350;
    const MP_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/";

    const app = document.getElementById("theft-app");
    const video = document.getElementById("live-video");
    const stack = document.getElementById("live-stack");
    const overlay = document.getElementById("overlay-canvas");
    const capture = document.getElementById("capture-canvas");
    const btnStart = document.getElementById("btn-start");
    const btnStop = document.getElementById("btn-stop");
    const statusEl = document.getElementById("live-status");
    const statusBox = document.getElementById("status-box");
    const objectList = document.getElementById("object-list");
    const alertFlash = document.getElementById("alert-flash");
    const alertLog = document.getElementById("alert-log");
    const alertLogEmpty = document.getElementById("alert-log-empty");
    const previewDialog = document.getElementById("preview-dialog");
    const previewImage = document.getElementById("preview-image");

    if (!app || !video || !overlay || !capture) return;

    const detectUrl = app.dataset.detectUrl;
    const csrfInput = app.querySelector("input[name=csrfmiddlewaretoken]");
    const csrfToken = csrfInput ? csrfInput.value : "";

    const STATE_COLORS = {
        idle: "#2980b9",
        touching: "#e67e22",
        moving: "#c0392b",
        alerting: "#e74c3c",
    };
    const HAND_COLOR = "#2c5f2d";

    let mediaStream = null;
    let running = false;
    let loopTimer = null;
    let audioCtx = null;
    let handsSolver = null;
    let handsReady = false;

    function setStatus(text) {
        if (statusEl) statusEl.textContent = text;
    }

    async function ensureAudio() {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return null;
        if (!audioCtx) audioCtx = new Ctx();
        if (audioCtx.state === "suspended") {
            try {
                await audioCtx.resume();
            } catch (e) {
                /* autoplay policy may still block */
            }
        }
        return audioCtx;
    }

    async function playAlertBeep() {
        const ctx = await ensureAudio();
        if (!ctx || ctx.state !== "running") return;

        const t = ctx.currentTime;
        const duration = 1.8;
        const master = ctx.createGain();
        master.gain.setValueAtTime(0.0001, t);
        master.gain.exponentialRampToValueAtTime(0.7, t + 0.04);
        master.gain.setValueAtTime(0.7, t + duration - 0.12);
        master.gain.exponentialRampToValueAtTime(0.0001, t + duration);
        master.connect(ctx.destination);

        // Dual-tone siren (security-alarm style)
        const oscA = ctx.createOscillator();
        const oscB = ctx.createOscillator();
        oscA.type = "square";
        oscB.type = "square";
        const gB = ctx.createGain();
        gB.gain.value = 0.55;
        oscA.connect(master);
        oscB.connect(gB);
        gB.connect(master);

        const steps = 10;
        for (let i = 0; i <= steps; i++) {
            const at = t + (i / steps) * duration;
            const high = i % 2 === 0;
            oscA.frequency.setValueAtTime(high ? 880 : 1480, at);
            oscB.frequency.setValueAtTime(high ? 660 : 1100, at);
        }

        oscA.start(t);
        oscB.start(t);
        oscA.stop(t + duration + 0.02);
        oscB.stop(t + duration + 0.02);
    }

    function openSnapshotPreview(snapshotUrl) {
        if (!previewDialog || !previewImage || !snapshotUrl) return;
        previewImage.src = snapshotUrl;
        if (typeof previewDialog.showModal === "function") {
            previewDialog.showModal();
        } else {
            window.open(snapshotUrl, "_blank");
        }
    }

    function flashAlert() {
        if (!alertFlash) return;
        alertFlash.hidden = false;
        alertFlash.classList.remove("theft-alert-flash--on");
        void alertFlash.offsetWidth;
        alertFlash.classList.add("theft-alert-flash--on");
        setTimeout(function () {
            alertFlash.classList.remove("theft-alert-flash--on");
            alertFlash.hidden = true;
        }, 1000);
    }

    function appendAlertLog(label, snapshotUrl) {
        if (alertLogEmpty) alertLogEmpty.hidden = true;
        const li = document.createElement("li");
        li.className = "theft-alert-item";

        const meta = document.createElement("div");
        meta.className = "theft-alert-meta";
        const time = new Date().toLocaleTimeString();
        // Object class name hidden — show time only
        // meta.textContent = time + " — " + (label || "object") + " moved with hand";
        meta.textContent = time + " — object moved with hand";
        li.appendChild(meta);

        if (snapshotUrl) {
            const actions = document.createElement("div");
            actions.className = "theft-alert-actions";

            const img = document.createElement("img");
            img.src = snapshotUrl;
            img.alt = "Alert snapshot — click to preview";
            img.className = "theft-alert-thumb";
            img.title = "Click to preview";
            img.addEventListener("click", function () {
                openSnapshotPreview(snapshotUrl);
            });

            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "camera-btn theft-alert-preview-btn";
            btn.textContent = "Preview";
            btn.addEventListener("click", function () {
                openSnapshotPreview(snapshotUrl);
            });

            actions.appendChild(img);
            actions.appendChild(btn);
            li.appendChild(actions);
        }
        alertLog.insertBefore(li, alertLog.firstChild);
    }

    function initHands() {
        return new Promise(function (resolve, reject) {
            if (typeof Hands === "undefined") {
                reject(new Error("MediaPipe Hands failed to load"));
                return;
            }
            if (handsSolver) {
                resolve(handsSolver);
                return;
            }
            const hands = new Hands({
                locateFile: function (file) {
                    return MP_CDN + file;
                },
            });
            hands.setOptions({
                maxNumHands: 2,
                modelComplexity: 0,
                minDetectionConfidence: 0.5,
                minTrackingConfidence: 0.5,
            });
            hands.onResults(function () {});
            handsSolver = hands;
            handsReady = true;
            resolve(hands);
        });
    }

    function detectHandsOnCanvas() {
        return new Promise(function (resolve) {
            if (!handsSolver || !handsReady || !capture.width || !capture.height) {
                resolve([]);
                return;
            }
            let settled = false;
            const finish = function (hands) {
                if (settled) return;
                settled = true;
                resolve(hands);
            };
            const timer = setTimeout(function () { finish([]); }, 400);
            handsSolver.onResults(function (results) {
                clearTimeout(timer);
                const hands = [];
                const list = results.multiHandLandmarks || [];
                list.forEach(function (lms) {
                    hands.push({
                        landmarks: lms.map(function (lm) {
                            return [lm.x, lm.y];
                        }),
                    });
                });
                finish(hands);
            });
            handsSolver.send({ image: capture }).catch(function () {
                clearTimeout(timer);
                finish([]);
            });
        });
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
        statusBox.hidden = true;
        btnStop.hidden = true;
        btnStart.hidden = false;
        setStatus("Camera is off. Tap Start camera to begin live detection.");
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

    async function openCamera() {
        const attempts = [
            {
                audio: false,
                video: {
                    facingMode: { ideal: "environment" },
                    width: { ideal: 1280, max: 1280 },
                    height: { ideal: 720, max: 720 },
                },
            },
            {
                audio: false,
                video: {
                    width: { ideal: 1280, max: 1280 },
                    height: { ideal: 720, max: 720 },
                },
            },
            { audio: false, video: true },
        ];
        let lastErr = null;
        for (let i = 0; i < attempts.length; i++) {
            try {
                return await navigator.mediaDevices.getUserMedia(attempts[i]);
            } catch (err) {
                lastErr = err;
            }
        }
        throw lastErr || new Error("getUserMedia failed");
    }

    async function startCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            setStatus("Camera API not available. Open this page over HTTPS (e.g. localtunnel) or use a desktop browser.");
            return;
        }

        await ensureAudio();
        setStatus("Loading hand tracker…");
        try {
            await initHands();
        } catch (err) {
            setStatus("Could not load MediaPipe Hands. Check your network and refresh.");
            return;
        }

        setStatus("Opening camera…");
        try {
            mediaStream = await openCamera();
        } catch (err) {
            setStatus("Could not open camera (" + (err && err.name) + "). Allow camera permission and try again.");
            return;
        }

        await applyWidestZoom(mediaStream);

        video.srcObject = mediaStream;
        stack.hidden = false;
        statusBox.hidden = false;
        btnStart.hidden = true;
        btnStop.hidden = false;

        try {
            await video.play();
        } catch (e) {
            /* autoplay may require user gesture; already in one */
        }

        running = true;
        setStatus("Detecting… touch an object and move it to trigger an alert.");
        scheduleNextFrame(0);
    }

    function scheduleNextFrame(delay) {
        if (!running) return;
        loopTimer = setTimeout(processFrame, delay);
    }

    function drawCaptureCanvas() {
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        if (!vw || !vh) return false;
        const scale = Math.min(1, CAPTURE_MAX_SIDE / Math.max(vw, vh));
        capture.width = Math.max(1, Math.round(vw * scale));
        capture.height = Math.max(1, Math.round(vh * scale));
        capture.getContext("2d").drawImage(video, 0, 0, capture.width, capture.height);
        return true;
    }

    function canvasToBlob() {
        return new Promise(function (resolve) {
            capture.toBlob(function (blob) { resolve(blob); }, "image/jpeg", JPEG_QUALITY);
        });
    }

    async function processFrame() {
        if (!running) return;
        const started = Date.now();

        try {
            if (!drawCaptureCanvas()) {
                scheduleNextFrame(MIN_INTERVAL_MS);
                return;
            }

            const hands = await detectHandsOnCanvas();
            const blob = await canvasToBlob();
            if (!blob) {
                scheduleNextFrame(MIN_INTERVAL_MS);
                return;
            }

            const formData = new FormData();
            formData.append("frame", blob, "frame.jpg");
            formData.append("hands", JSON.stringify(hands));

            const resp = await fetch(detectUrl, {
                method: "POST",
                headers: { "X-CSRFToken": csrfToken },
                body: formData,
                credentials: "same-origin",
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
                updateObjectList(data);
                if (data.alert) {
                    flashAlert();
                    await playAlertBeep();
                    appendAlertLog(data.alert_label, data.snapshot_data_url);
                    // setStatus("ALERT: " + (data.alert_label || "object") + " moved with a hand.");
                    setStatus("ALERT: object moved with a hand.");
                } else {
                    const nObj = (data.objects || []).length;
                    const nHand = (data.hands || []).length;
                    setStatus(
                        "Detecting… " + nObj + " object" + (nObj === 1 ? "" : "s") +
                        ", " + nHand + " hand" + (nHand === 1 ? "" : "s") + "."
                    );
                }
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

        const fontSize = Math.max(14, Math.round(vh / 28));
        ctx.font = "bold " + fontSize + "px Georgia, serif";
        ctx.textBaseline = "bottom";
        ctx.lineJoin = "round";

        (data.objects || []).forEach(function (obj) {
            const color = STATE_COLORS[obj.state] || STATE_COLORS.idle;
            const x = obj.box[0] * vw;
            const y = obj.box[1] * vh;
            const w = (obj.box[2] - obj.box[0]) * vw;
            const h = (obj.box[3] - obj.box[1]) * vh;

            ctx.strokeStyle = color;
            ctx.lineWidth = Math.max(3, Math.round(vh / 180));
            if (obj.coasting) {
                ctx.setLineDash([8, 6]);
            } else {
                ctx.setLineDash([]);
            }
            ctx.strokeRect(x, y, w, h);
            ctx.setLineDash([]);

            // Class name hidden on live overlay
            // const label = obj.label + " (" + obj.state + (obj.coasting ? ", held" : "") + ")";
            const label = obj.state + (obj.coasting ? " (held)" : "");
            const textY = y - 6 > fontSize ? y - 6 : y + h + fontSize + 6;
            ctx.lineWidth = 4;
            ctx.strokeStyle = "#ffffff";
            ctx.strokeText(label, x, textY);
            ctx.fillStyle = color;
            ctx.fillText(label, x, textY);
        });

        const connections = data.hand_connections || [];
        (data.hands || []).forEach(function (hand) {
            const pts = hand.landmarks || [];
            ctx.strokeStyle = HAND_COLOR;
            ctx.lineWidth = Math.max(2, Math.round(vh / 250));
            connections.forEach(function (pair) {
                const a = pts[pair[0]];
                const b = pts[pair[1]];
                if (!a || !b) return;
                ctx.beginPath();
                ctx.moveTo(a[0] * vw, a[1] * vh);
                ctx.lineTo(b[0] * vw, b[1] * vh);
                ctx.stroke();
            });
            pts.forEach(function (p) {
                ctx.fillStyle = HAND_COLOR;
                ctx.beginPath();
                ctx.arc(p[0] * vw, p[1] * vh, Math.max(3, vh / 120), 0, Math.PI * 2);
                ctx.fill();
            });
        });
    }

    function updateObjectList(data) {
        objectList.innerHTML = "";
        (data.objects || []).forEach(function (obj) {
            const color = STATE_COLORS[obj.state] || STATE_COLORS.idle;
            const li = document.createElement("li");
            const badge = document.createElement("span");
            badge.className = "detection-badge";
            badge.style.borderColor = color;
            badge.style.color = color;
            // badge.textContent =
            //     obj.label + ": " + obj.state +
            //     (obj.coasting ? " [held]" : "") +
            //     " (" + obj.confidence + "%)";
            badge.textContent =
                obj.state +
                (obj.coasting ? " [held]" : "") +
                " (" + obj.confidence + "%)";
            li.appendChild(badge);
            objectList.appendChild(li);
        });
    }

    btnStart.addEventListener("click", startCamera);
    btnStop.addEventListener("click", stopCamera);
    window.addEventListener("pagehide", stopCamera);
})();
