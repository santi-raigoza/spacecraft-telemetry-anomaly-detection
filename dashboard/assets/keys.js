// Esc closes the injection drawer.
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  const drawer = document.getElementById("inject-drawer");
  if (drawer && drawer.classList.contains("open")) document.getElementById("inject-close").click();
});
