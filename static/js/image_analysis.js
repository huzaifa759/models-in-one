(function () {
    const fileInput = document.querySelector(".image-file-input");
    const previewWrap = document.getElementById("image-preview-wrap");
    const previewImg = document.getElementById("image-preview");

    if (fileInput && previewWrap && previewImg) {
        fileInput.addEventListener("change", function () {
            const file = fileInput.files && fileInput.files[0];
            if (!file) {
                previewWrap.hidden = true;
                previewImg.removeAttribute("src");
                return;
            }
            const reader = new FileReader();
            reader.onload = function (e) {
                previewImg.src = e.target.result;
                previewWrap.hidden = false;
            };
            reader.readAsDataURL(file);
        });
    }

    const dataEl = document.getElementById("analysis-data");
    const imageDataEl = document.getElementById("image-data-url");
    const canvas = document.getElementById("analysis-overlay");
    if (!dataEl || !canvas) {
        return;
    }

    const analysis = JSON.parse(dataEl.textContent);
    const ctx = canvas.getContext("2d");

    function drawOverlay(imageSrc) {
        const img = new Image();
        img.onload = function () {
            const maxWidth = canvas.parentElement.clientWidth || img.width;
            const scale = Math.min(1, maxWidth / img.width);
            canvas.width = img.width * scale;
            canvas.height = img.height * scale;

            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

            const scaleX = canvas.width / img.width;
            const scaleY = canvas.height / img.height;

            (analysis.shapes || []).forEach(function (shape) {
                const bbox = shape.bbox;
                if (!bbox) return;
                const x = bbox[0] * scaleX;
                const y = bbox[1] * scaleY;
                const w = (bbox[2] - bbox[0]) * scaleX;
                const h = (bbox[3] - bbox[1]) * scaleY;
                ctx.strokeStyle = "#e67e22";
                ctx.lineWidth = 2;
                ctx.strokeRect(x, y, w, h);
            });

            (analysis.text_blocks || []).forEach(function (block) {
                const bbox = block.bbox;
                if (!bbox) return;
                const x = bbox[0] * scaleX;
                const y = bbox[1] * scaleY;
                const w = (bbox[2] - bbox[0]) * scaleX;
                const h = (bbox[3] - bbox[1]) * scaleY;
                ctx.strokeStyle = "#2980b9";
                ctx.lineWidth = 2;
                ctx.strokeRect(x, y, w, h);
            });
        };
        img.src = imageSrc;
    }

    if (imageDataEl) {
        drawOverlay(JSON.parse(imageDataEl.textContent));
    } else if (previewImg && previewImg.src) {
        drawOverlay(previewImg.src);
    }
})();
