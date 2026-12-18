// The gallery, notebook header and inline Colab links share the same URL prefix.
if (location.hostname === "docs.pybamm.org") {
  const colabUrl = document.currentScript.dataset.colabUrl;
  document.addEventListener("click", (event) => {
    if (event.target.closest(`a[href^="${colabUrl}"]`)) {
      window.plausible?.("Open in Colab");
    }
  });
}
