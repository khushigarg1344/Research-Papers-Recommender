function showLoader() {
    document.getElementById("loader").style.display = "block";
}

function copyText(text) {
    navigator.clipboard.writeText(text);
    alert("Transcript copied ✅");
}
