const form = document.getElementById("form");
const out = document.getElementById("out");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  out.textContent = "Processing...";

  const fileInput = document.getElementById("file");
  const modelType = document.getElementById("model_type").value;
  const returnFeatures = document.getElementById("return_features").checked;

  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("model_type", modelType);
  fd.append("return_features", String(returnFeatures));

  try {
    const res = await fetch("/predict", { method: "POST", body: fd });
    const data = await res.json();
    out.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    out.textContent = String(err);
  }
});
