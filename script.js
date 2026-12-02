
const imageInput = document.getElementById("imageInput");
const dropzone = document.getElementById("dropzone");
const previewBox = document.getElementById("previewBox");
const originalImage = document.getElementById("originalImage");
const fileName = document.getElementById("fileName");
const removeButton = document.getElementById("removeButton");
const reconstructButton = document.getElementById("reconstructButton");
const statusText = document.getElementById("status");
const resultImage = document.getElementById("resultImage");
const emptyState = document.getElementById("emptyState");
const downloadButton = document.getElementById("downloadButton");

let selectedFile = null;
let resultUrl = null;

function setFile(file) {
    if (!file) return;

    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
        statusText.textContent = "Please select a PNG, JPG or WEBP image.";
        return;
    }

    if (file.size > 15 * 1024 * 1024) {
        statusText.textContent = "Image must be smaller than 15 MB.";
        return;
    }

    selectedFile = file;
    originalImage.src = URL.createObjectURL(file);
    fileName.textContent = file.name;

    dropzone.classList.add("hidden");
    previewBox.classList.remove("hidden");
    reconstructButton.disabled = false;
    statusText.textContent = "Image ready for reconstruction.";

    resultImage.classList.add("hidden");
    emptyState.classList.remove("hidden");
    downloadButton.classList.add("hidden");

    if (resultUrl) URL.revokeObjectURL(resultUrl);
    resultUrl = null;
}

imageInput.addEventListener("change", event => {
    setFile(event.target.files[0]);
});

removeButton.addEventListener("click", () => {
    selectedFile = null;
    imageInput.value = "";
    originalImage.removeAttribute("src");
    previewBox.classList.add("hidden");
    dropzone.classList.remove("hidden");
    reconstructButton.disabled = true;
    statusText.textContent = "Upload an image to get started.";
});

["dragenter", "dragover"].forEach(eventName => {
    dropzone.addEventListener(eventName, event => {
        event.preventDefault();
        dropzone.classList.add("dragover");
    });
});

["dragleave", "drop"].forEach(eventName => {
    dropzone.addEventListener(eventName, event => {
        event.preventDefault();
        dropzone.classList.remove("dragover");
    });
});

dropzone.addEventListener("drop", event => {
    setFile(event.dataTransfer.files[0]);
});

reconstructButton.addEventListener("click", async () => {
    if (!selectedFile) return;

    const formData = new FormData();
    formData.append("file", selectedFile);

    reconstructButton.disabled = true;
    reconstructButton.querySelector("span").textContent = "Processing...";
    statusText.textContent = "AI model is reconstructing your image. Please wait.";

    try {
        const response = await fetch("/api/reconstruct", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            let message = "Reconstruction failed.";
            try {
                const data = await response.json();
                message = data.detail || message;
            } catch {}
            throw new Error(message);
        }

        const blob = await response.blob();

        if (resultUrl) URL.revokeObjectURL(resultUrl);
        resultUrl = URL.createObjectURL(blob);

        resultImage.src = resultUrl;
        resultImage.classList.remove("hidden");
        emptyState.classList.add("hidden");

        downloadButton.href = resultUrl;
        downloadButton.classList.remove("hidden");

        statusText.textContent = "Reconstruction completed successfully.";
    } catch (error) {
        statusText.textContent = error.message;
    } finally {
        reconstructButton.disabled = !selectedFile;
        reconstructButton.querySelector("span").textContent = "Reconstruct face";
    }
});
