document.addEventListener("DOMContentLoaded", () => {
  const alerts = document.querySelectorAll("[data-auto-hide]");
  alerts.forEach((alert) => {
    setTimeout(() => {
      alert.style.display = "none";
    }, 4000);
  });
});
