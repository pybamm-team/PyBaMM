// The phone search button opens the dialog of the DocSearch button the header hides
document.addEventListener("click", (event) => {
  if (event.target.closest(".docsearch-phone")) {
    document.querySelector(".docsearch-box .DocSearch-Button")?.click();
  }
});
