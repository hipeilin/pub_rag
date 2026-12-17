// Light/dark theme switch. Loaded as a classic script in <head> so a saved
// choice applies before the page paints. With no saved choice, the page
// follows the system setting (prefers-color-scheme in style.css).

(function () {
  var root = document.documentElement;
  var dark = window.matchMedia("(prefers-color-scheme: dark)");

  function saved() {
    try { return localStorage.getItem("theme"); } catch (e) { return null; }
  }

  function current() {
    return root.dataset.theme || (dark.matches ? "dark" : "light");
  }

  var initial = saved();
  if (initial === "light" || initial === "dark") root.dataset.theme = initial;

  document.addEventListener("DOMContentLoaded", function () {
    var button = document.getElementById("theme-toggle");
    if (!button) return;

    function label() {
      var next = current() === "dark" ? "light" : "dark";
      button.setAttribute("aria-label", "Switch to " + next + " theme");
      button.title = "Switch to " + next + " theme";
    }

    button.addEventListener("click", function () {
      var next = current() === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      try { localStorage.setItem("theme", next); } catch (e) { /* private mode */ }
      label();
    });

    dark.addEventListener("change", label);
    label();
  });
})();
