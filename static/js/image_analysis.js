/** Camera / gallery upload helpers. Detection overlays (incl. equations) are SVG in the template. */
(function () {
    const MAX_SIDE = 1280;
    const JPEG_QUALITY = 0.82;

    const fileInput = document.querySelector(".image-file-input");
    const fileInfo = document.getElementById("file-selected-info");
    const submitBtn = document.getElementById("analyze-btn");
    const form = document.querySelector(".image-upload-form");
    const video = document.getElementById("camera-preview");
    const canvas = document.getElementById("capture-canvas");
    const shotPreview = document.getElementById("shot-preview");
    const statusEl = document.getElementById("camera-status");
    const btnOpen = document.getElementById("btn-open-camera");
    const btnSnap = document.getElementById("btn-snap");
    const btnRetake = document.getElementById("btn-retake");
    const btnClose = document.getElementById("btn-close-camera");

    let mediaStream = null;
    let selectedFile = null;

    function setStatus(text) {
        if (statusEl) statusEl.textContent = text;
    }

    function setReady(file, label) {
        selectedFile = file;
        if (fileInfo) {
            fileInfo.hidden = false;
            fileInfo.textContent = label;
        }
        if (submitBtn) submitBtn.disabled = !file;
    }

    function setInputFile(file) {
        const transfer = new DataTransfer();
        transfer.items.add(file);
        fileInput.files = transfer.files;
    }

    function stopCamera() {
        if (mediaStream) {
            mediaStream.getTracks().forEach(function (t) {
                t.stop();
            });
            mediaStream = null;
        }
        if (video) {
            video.srcObject = null;
            video.hidden = true;
        }
        if (btnSnap) btnSnap.hidden = true;
        if (btnClose) btnClose.hidden = true;
        if (btnOpen) btnOpen.hidden = false;
    }

    function canvasToFile(sourceCanvas, name) {
        return new Promise(function (resolve, reject) {
            sourceCanvas.toBlob(
                function (blob) {
                    if (!blob) {
                        reject(new Error("Could not create image"));
                        return;
                    }
                    resolve(new File([blob], name, { type: "image/jpeg" }));
                },
                "image/jpeg",
                JPEG_QUALITY
            );
        });
    }

    function drawScaled(videoEl, destCanvas) {
        const vw = videoEl.videoWidth || 1280;
        const vh = videoEl.videoHeight || 720;
        const scale = Math.min(1, MAX_SIDE / Math.max(vw, vh));
        const w = Math.max(1, Math.round(vw * scale));
        const h = Math.max(1, Math.round(vh * scale));
        destCanvas.width = w;
        destCanvas.height = h;
        destCanvas.getContext("2d").drawImage(videoEl, 0, 0, w, h);
    }

    async function openCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            setStatus("Camera API not available. Use Choose from gallery, or open via HTTPS (localtunnel).");
            return;
        }

        stopCamera();
        setStatus("Opening camera…");

        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {
                    facingMode: { ideal: "environment" },
                    width: { ideal: 1280, max: 1280 },
                    height: { ideal: 720, max: 720 },
                },
            });
        } catch (err) {
            setStatus("Could not open camera (" + (err && err.name) + "). Use Choose from gallery, or allow camera permission over HTTPS.");
            return;
        }

        video.srcObject = mediaStream;
        video.hidden = false;
        if (shotPreview) {
            shotPreview.hidden = true;
            shotPreview.removeAttribute("src");
        }
        btnOpen.hidden = true;
        btnSnap.hidden = false;
        btnClose.hidden = false;
        if (btnRetake) btnRetake.hidden = true;
        setStatus("Point at the page, then tap Capture.");
        try {
            await video.play();
        } catch (e) {
            /* autoplay may require user gesture; already in one */
        }
    }

    async function snapPhoto() {
        if (!video || !canvas || video.readyState < 2) {
            setStatus("Camera not ready yet — wait a moment and try again.");
            return;
        }

        drawScaled(video, canvas);
        stopCamera();

        try {
            const file = await canvasToFile(canvas, "capture.jpg");
            setInputFile(file);
            setReady(file, "Captured photo (" + Math.round(file.size / 1024) + " KB) — tap Analyze");

            if (shotPreview) {
                if (shotPreview.src && shotPreview.src.startsWith("blob:")) {
                    URL.revokeObjectURL(shotPreview.src);
                }
                shotPreview.src = URL.createObjectURL(file);
                shotPreview.hidden = false;
            }
            if (btnRetake) btnRetake.hidden = false;
            if (btnOpen) btnOpen.hidden = false;
            setStatus("Photo ready. Tap Analyze image.");
        } catch (e) {
            setStatus("Capture failed. Try again.");
        }
    }

    function compressGalleryFile(file) {
        return new Promise(function (resolve, reject) {
            const url = URL.createObjectURL(file);
            const img = new Image();
            img.onload = function () {
                URL.revokeObjectURL(url);
                let w = img.width;
                let h = img.height;
                const longest = Math.max(w, h);
                if (longest > MAX_SIDE) {
                    const scale = MAX_SIDE / longest;
                    w = Math.round(w * scale);
                    h = Math.round(h * scale);
                }
                canvas.width = w;
                canvas.height = h;
                canvas.getContext("2d").drawImage(img, 0, 0, w, h);
                canvasToFile(canvas, "gallery.jpg").then(resolve).catch(reject);
            };
            img.onerror = function () {
                URL.revokeObjectURL(url);
                reject(new Error("Could not read gallery image"));
            };
            img.src = url;
        });
    }

    if (btnOpen) btnOpen.addEventListener("click", openCamera);
    if (btnSnap) btnSnap.addEventListener("click", snapPhoto);
    if (btnClose) {
        btnClose.addEventListener("click", function () {
            stopCamera();
            setStatus("Camera closed. Use Take photo or Choose from gallery.");
        });
    }
    if (btnRetake) {
        btnRetake.addEventListener("click", function () {
            if (shotPreview) {
                shotPreview.hidden = true;
                shotPreview.removeAttribute("src");
            }
            selectedFile = null;
            if (submitBtn) submitBtn.disabled = true;
            if (fileInfo) fileInfo.hidden = true;
            openCamera();
        });
    }

    if (fileInput) {
        fileInput.addEventListener("change", function () {
            const file = fileInput.files && fileInput.files[0];
            if (!file) return;

            stopCamera();
            setStatus("Compressing gallery image…");
            if (submitBtn) submitBtn.disabled = true;

            compressGalleryFile(file)
                .then(function (compressed) {
                    setInputFile(compressed);
                    setReady(
                        compressed,
                        "Gallery image (" + Math.round(compressed.size / 1024) + " KB) — tap Analyze"
                    );
                    if (shotPreview) {
                        shotPreview.src = URL.createObjectURL(compressed);
                        shotPreview.hidden = false;
                    }
                    if (btnRetake) btnRetake.hidden = true;
                    setStatus("Image ready. Tap Analyze image.");
                })
                .catch(function () {
                    setReady(file, file.name + " — tap Analyze (uncompressed)");
                    setStatus("Could not compress — uploading as-is.");
                });
        });
    }

    if (form && submitBtn && fileInput) {
        form.addEventListener("submit", function (event) {
            if (!fileInput.files || !fileInput.files[0]) {
                event.preventDefault();
                setStatus("Take a photo or choose an image first.");
                return;
            }
            submitBtn.disabled = true;
            submitBtn.textContent = "Analyzing…";
            stopCamera();
        });
    }
})();
