const validRoutes = new Set(["home", "direction-1", "direction-2", "direction-3", "direction-4", "direction-5", "direction-6", "direction-6-extension", "direction-7", "direction-8", "direction-9"]);
const views = [...document.querySelectorAll("[data-view]")];
const routeLinks = [...document.querySelectorAll("[data-route]")];

function currentRoute() {
  const route = window.location.hash.slice(1);
  if (validRoutes.has(route)) return route;
  const targetRoute = document.getElementById(route)?.closest("[data-view]")?.dataset.view;
  return validRoutes.has(targetRoute) ? targetRoute : "home";
}

function showRoute(route, updateHash = false) {
  const nextRoute = validRoutes.has(route) ? route : "home";

  views.forEach((view) => {
    view.hidden = view.dataset.view !== nextRoute;
  });

  routeLinks.forEach((link) => {
    const isActive = link.dataset.route === nextRoute;
    link.classList.toggle("active", isActive);
    if (link.closest(".site-nav")) {
      link.setAttribute("aria-current", isActive ? "page" : "false");
    }
  });

  if (updateHash && window.location.hash !== `#${nextRoute}`) {
    history.pushState(null, "", `#${nextRoute}`);
  }

  const target = document.getElementById(window.location.hash.slice(1));
  if (target?.closest("[data-view]")?.dataset.view === nextRoute) {
    target.scrollIntoView({ block: "start", behavior: "auto" });
  } else {
    window.scrollTo({ top: 0, behavior: "auto" });
  }
}

routeLinks.forEach((link) => {
  link.addEventListener("click", (event) => {
    event.preventDefault();
    showRoute(link.dataset.route, true);
  });
});

window.addEventListener("hashchange", () => showRoute(currentRoute()));
showRoute(currentRoute());

const dialog = document.getElementById("image-dialog");
const dialogImage = document.getElementById("dialog-image");
const dialogImageStage = document.getElementById("dialog-image-stage");
const dialogCaption = document.getElementById("dialog-caption");

document.querySelectorAll("[data-zoom]").forEach((image) => {
  image.addEventListener("click", () => {
    dialogImage.src = image.src;
    dialogImage.alt = image.alt;
    dialogImageStage.classList.toggle("has-coordinate-guides", Boolean(image.closest(".coordinate-frame")));
    const caption = image.closest("figure")?.querySelector("figcaption")?.innerText || image.alt;
    dialogCaption.textContent = caption;
    dialog.showModal();
  });
});

document.getElementById("dialog-close").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) dialog.close();
});

