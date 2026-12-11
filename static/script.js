// =========================================================
// EcoSort AI – front-end logic
// 1. Choose or drag & drop an image  -> show a preview
// 2. Click "Classify Waste"          -> send it to Flask (/predict)
// 3. Show the real prediction that comes back from the CNN
// =========================================================

const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_SIZE_MB = 10;

const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const dropzoneEmpty = document.getElementById("dropzone-empty");
const dropzonePreview = document.getElementById("dropzone-preview");
const preview = document.getElementById("preview");
const fileName = document.getElementById("file-name");
const classifyBtn = document.getElementById("classify-btn");
const errorBox = document.getElementById("error");

let selectedFile = null;

// ---------- Helpers ----------
function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
}

function hideError() {
    errorBox.classList.add("hidden");
}

function setLoading(isLoading) {
    classifyBtn.disabled = isLoading || !selectedFile;
    classifyBtn.querySelector(".btn-label").textContent = isLoading ? "Classifying..." : "Classify Waste";
    classifyBtn.querySelector(".spinner").classList.toggle("hidden", !isLoading);
}

// ---------- Choosing a file ----------
function handleFile(file) {
    hideError();
    if (!file) return;

    if (!ALLOWED_TYPES.includes(file.type)) {
        showError("Please choose a JPG, PNG or WEBP image.");
        return;
    }
    if (file.size > MAX_SIZE_MB * 1024 * 1024) {
        showError(`The image is too large. The maximum size is ${MAX_SIZE_MB} MB.`);
        return;
    }

    selectedFile = file;
    preview.src = URL.createObjectURL(file);
    fileName.textContent = file.name;
    dropzoneEmpty.classList.add("hidden");
    dropzonePreview.classList.remove("hidden");
    classifyBtn.disabled = false;
}

fileInput.addEventListener("change", () => {
    handleFile(fileInput.files[0]);
    fileInput.value = "";   // lets you pick the same file again later
});

// "Take Photo" button (opens the camera on phones)
const cameraInput = document.getElementById("camera-input");
cameraInput.addEventListener("change", () => {
    handleFile(cameraInput.files[0]);
    cameraInput.value = "";
});

// ---------- Start again with a new image ----------
function resetAll() {
    selectedFile = null;
    fileInput.value = "";
    preview.removeAttribute("src");
    dropzonePreview.classList.add("hidden");
    dropzoneEmpty.classList.remove("hidden");
    classifyBtn.disabled = true;
    hideError();

    document.getElementById("result").classList.add("hidden");
    document.getElementById("not-waste").classList.add("hidden");
    document.getElementById("result-empty").classList.remove("hidden");
    document.getElementById("top3").innerHTML = "";
    clearBins();
    binMessage.textContent = DEFAULT_BIN_MESSAGE;
    binMessage.classList.remove("done");

    document.getElementById("upload-form").scrollIntoView({ behavior: "smooth", block: "center" });
}

document.getElementById("reset-btn").addEventListener("click", resetAll);
document.getElementById("not-waste-reset").addEventListener("click", resetAll);

// ---------- Drag & drop ----------
["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
    });
});

["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
    });
});

dropzone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));

// ---------- Sending the image to Flask ----------
form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    hideError();
    setLoading(true);

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
        const response = await fetch("/predict", { method: "POST", body: formData });
        const data = await response.json();

        if (!response.ok) {
            showError(data.error || "Something went wrong. Please try again.");
        } else {
            showResult(data);
        }
    } catch (err) {
        showError("Could not reach the server. Is app.py running?");
    } finally {
        setLoading(false);
    }
});

// ---------- Showing the result ----------
function showResult(data) {
    document.getElementById("result-empty").classList.add("hidden");

    // The photo does not look like waste: show a message, no bin
    if (data.not_waste) {
        document.getElementById("result").classList.add("hidden");
        document.getElementById("not-waste").classList.remove("hidden");
        document.getElementById("not-waste-image").src = preview.src;
        document.getElementById("not-waste-message").textContent = data.message;
        clearBins();
        binMessage.textContent = "Not sorted – please photograph a single waste item.";
        binMessage.classList.remove("done");
        return;
    }

    document.getElementById("not-waste").classList.add("hidden");
    document.getElementById("result").classList.remove("hidden");

    document.getElementById("result-image").src = preview.src;
    document.getElementById("result-label").textContent = data.label;
    document.getElementById("result-confidence").textContent = data.confidence.toFixed(1) + "%";
    document.getElementById("result-type").textContent = data.waste_type;
    document.getElementById("result-bin").textContent = data.bin;
    document.getElementById("result-tip").textContent = data.tip;

    // Confidence bar (start at 0 so it animates)
    const bar = document.getElementById("confidence-bar");
    bar.style.width = "0";
    requestAnimationFrame(() => { bar.style.width = data.confidence + "%"; });

    // Biodegradable / Non-biodegradable / Hazardous badge
    const badge = document.getElementById("result-category");
    badge.textContent = data.category;
    badge.className = "badge " + data.category.toLowerCase();

    // Bin colour dot
    document.getElementById("bin-dot").style.background = data.color;

    // Low-confidence warning
    const warning = document.getElementById("warning");
    if (data.warning) {
        warning.textContent = data.warning;
        warning.classList.remove("hidden");
    } else {
        warning.classList.add("hidden");
    }

    // Top 3 predictions
    const list = document.getElementById("top3");
    list.innerHTML = "";
    data.top3.forEach((item, index) => {
        const li = document.createElement("li");
        li.className = "top3-item";
        li.innerHTML = `
            <span class="top3-name"></span>
            <div class="top3-bar"><div></div></div>
            <span class="top3-value">${item.confidence.toFixed(1)}%</span>`;
        li.querySelector(".top3-name").textContent = `${index + 1}. ${item.label}`;
        list.appendChild(li);
        requestAnimationFrame(() => {
            li.querySelector(".top3-bar div").style.width = item.confidence + "%";
        });
    });

    // Animate the item into its dustbin
    dropIntoBin(data.bin_key, data.label, data.bin);
}

// =========================================================
// Animated dustbins
// =========================================================
const binsBox = document.getElementById("bins");
const binMessage = document.getElementById("bin-message");
const DEFAULT_BIN_MESSAGE = binMessage.textContent;

function wait(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

function clearBins() {
    binsBox.classList.remove("sorting");
    document.querySelectorAll(".bin-item").forEach((bin) => {
        bin.classList.remove("active", "target", "open", "bounce");
    });
    document.querySelectorAll(".bin-chip").forEach((chip) => chip.classList.remove("hit"));
}

async function dropIntoBin(binKey, label, binName) {
    const bin = document.querySelector(`.bin-item[data-key="${binKey}"]`);
    if (!bin) return;

    clearBins();
    bin.classList.add("target");
    binsBox.classList.add("sorting");

    // 1. Scroll so the bins are visible
    const binsCard = document.getElementById("bins-card");
    binsCard.scrollIntoView({ behavior: "smooth", block: "center" });
    await wait(650);

    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (!reduceMotion) {
        // 2. Create a small copy of the photo above the bins
        const flyer = document.createElement("img");
        flyer.src = preview.src;
        flyer.className = "flyer";
        document.body.appendChild(flyer);

        const size = 90;
        const binsRect = binsBox.getBoundingClientRect();
        const startX = binsRect.left + binsRect.width / 2 - size / 2;
        const startY = binsRect.top - size + 4;
        flyer.style.left = startX + "px";
        flyer.style.top = startY + "px";

        // 3. Target = the opening of the chosen bin
        const binRect = bin.querySelector(".bin-svg").getBoundingClientRect();
        const endX = binRect.left + binRect.width / 2 - size / 2;
        const endY = binRect.top + binRect.height * 0.22 - size / 2;
        const dx = endX - startX;
        const dy = endY - startY;

        // 4. Open the lid and fly the photo in an arc into the bin
        bin.classList.add("open");
        const flight = flyer.animate([
            { transform: "translate(0, 0) scale(0.4) rotate(0deg)", opacity: 0 },
            { transform: "translate(0, 0) scale(1) rotate(0deg)", opacity: 1, offset: 0.18 },
            { transform: `translate(${dx * 0.55}px, ${dy * 0.55 - 70}px) scale(0.75) rotate(160deg)`, opacity: 1, offset: 0.6 },
            { transform: `translate(${dx}px, ${dy}px) scale(0.18) rotate(330deg)`, opacity: 0.4 },
        ], { duration: 1300, easing: "ease-in-out", fill: "forwards" });

        await flight.finished;
        flyer.remove();
        bin.classList.remove("open");
    }

    // 5. Highlight the bin, bounce it and add 1 to its counter
    binsBox.classList.remove("sorting");
    bin.classList.add("active", "bounce");
    const counter = bin.querySelector(".bin-count");
    counter.textContent = Number(counter.textContent) + 1;
    const chip = [...bin.querySelectorAll(".bin-chip")].find((c) => c.dataset.label === label);
    if (chip) chip.classList.add("hit");
    binMessage.textContent = `${label} → ${binName}`;
    binMessage.classList.add("done");
    setTimeout(() => bin.classList.remove("bounce"), 600);
}
