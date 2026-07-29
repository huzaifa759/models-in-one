/** File upload and URL helpers for animal detection. */
(function () {
    const MAX_SIDE = 1280;
    const JPEG_QUALITY = 0.82;

    const fileInput = document.querySelector(".image-file-input");
    const urlInput = document.querySelector(".image-url-input");
    const fileInfo = document.getElementById("file-selected-info");
    const submitBtn = document.getElementById("analyze-btn");
    const form = document.querySelector(".animal-upload-form");
    const canvas = document.getElementById("compress-canvas");
    const shotPreview = document.getElementById("shot-preview");

    function hasUrl() {
        return urlInput && urlInput.value.trim().length > 0;
    }

    function hasFile() {
        return fileInput && fileInput.files && fileInput.files[0];
    }

    function updateSubmitState() {
        if (submitBtn) submitBtn.disabled = !(hasFile() || hasUrl());
    }

    function setReady(file, label) {
        if (fileInfo) {
            fileInfo.hidden = false;
            fileInfo.textContent = label;
        }
        if (urlInput) urlInput.value = "";
        updateSubmitState();
    }

    function setInputFile(file) {
        const transfer = new DataTransfer();
        transfer.items.add(file);
        fileInput.files = transfer.files;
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

    function compressFile(file) {
        if (!canvas) {
            return Promise.resolve(file);
        }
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
                canvasToFile(canvas, file.name || "upload.jpg")
                    .then(resolve)
                    .catch(reject);
            };
            img.onerror = function () {
                URL.revokeObjectURL(url);
                reject(new Error("Could not read image"));
            };
            img.src = url;
        });
    }

    if (fileInput) {
        fileInput.addEventListener("change", function () {
            const file = fileInput.files && fileInput.files[0];
            if (!file) return;

            if (submitBtn) submitBtn.disabled = true;

            compressFile(file)
                .then(function (compressed) {
                    setInputFile(compressed);
                    setReady(
                        compressed,
                        "Selected: " +
                            compressed.name +
                            " (" +
                            Math.round(compressed.size / 1024) +
                            " KB)"
                    );
                    if (shotPreview) {
                        if (shotPreview.src && shotPreview.src.startsWith("blob:")) {
                            URL.revokeObjectURL(shotPreview.src);
                        }
                        shotPreview.src = URL.createObjectURL(compressed);
                        shotPreview.hidden = false;
                    }
                })
                .catch(function () {
                    setReady(file, "Selected: " + file.name);
                });
        });
    }

    if (urlInput) {
        urlInput.addEventListener("input", function () {
            if (hasUrl()) {
                if (fileInput) fileInput.value = "";
                if (fileInfo) fileInfo.hidden = true;
                if (shotPreview) {
                    shotPreview.hidden = true;
                    shotPreview.removeAttribute("src");
                }
            }
            updateSubmitState();
        });
    }

    if (form && submitBtn) {
        form.addEventListener("submit", function (event) {
            if (!hasFile() && !hasUrl()) {
                event.preventDefault();
                return;
            }
            if (hasFile() && hasUrl()) {
                event.preventDefault();
                return;
            }
            submitBtn.disabled = true;
            submitBtn.textContent = "Detecting…";
        });
    }

    updateSubmitState();
})();
