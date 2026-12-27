import { drawCylinder, drawMark, drawRing, litres } from "./draw.js";
import { ease, mix, mixCamera } from "./motion.js";

const canvas = document.querySelector("#view");
const pen = canvas.getContext("2d");
const caption = document.querySelector("#caption");
const query = new URLSearchParams(location.search);

const picture = async (name) => {
  const image = new Image();
  image.src = `assets/${name}.webp`;
  await image.decode();
  return image;
};
const story = await (await fetch("assets/story.json")).json();
const names = ["harbour-2024", "harbour-2026", "tank-2026"];
const pictures = Object.fromEntries(
  await Promise.all(names.map(async (name) => [name, await picture(name)])),
);

const tanks = Object.values(story.tanks);
const example = story.tanks[story.example.id];
const clear = (tank, year) => tank[year] && tank[year].roof !== null;
const inBoth = tanks.filter((tank) => clear(tank, "2024") && clear(tank, "2026"));
const total = (chosen, year) => chosen.reduce((sum, tank) => sum + litres(tank, tank[year].roof, story.inset), 0);
const turned = (year) => ((story.bearing[year] + 180) % 360) - 180;

const harbour = { x: 1850, y: 1790, width: 3690, height: 2075, angle: 0 };
const near = (year) => ({ x: story.example.at[0], y: story.example.at[1], width: 150, height: 150, angle: -turned(year) });

const million = (value) => (value / 1e6).toFixed(value < 1e8 ? 1 : 0);

const scenes = [
  {
    camera: { ...harbour, x: 1500, y: 1120, width: 2900, height: 1630 },
    text: "Rotterdam, from space.<small>Radar sees it at night and through clouds.</small>",
  },
  {
    camera: harbour,
    text: "Find the tanks.",
    draw: (time) => tanks.forEach((tank, index) => tank["2026"] && drawMark(pen, story, tank, "2026", ease(time * 1.2 - index / 60))),
  },
  {
    camera: near("2026"),
    close: "2026",
    text: "The roof floats on the oil.<small>Its height is the oil level.</small>",
    draw: (time) => {
      drawRing(pen, story, example, "2026", 0, ease(time - 1.6), "ground");
      drawRing(pen, story, example, "2026", example.wall, ease(time - 2.6), "top edge");
      drawRing(pen, story, example, "2026", example["2026"].roof, ease(time - 3.8), "roof");
    },
  },
  {
    camera: near("2026"),
    close: "2026",
    text: () => `${example["2026"].roof} of ${example.wall} m.<small>${million(litres(example, example["2026"].roof, story.inset))} million litres of oil</small>`,
    draw: (time) => drawCylinder(pen, story, example, "2026", example["2026"].roof * ease(time / 1.8 - 0.3), 1),
  },
  {
    camera: harbour,
    text: () => `${tanks.filter((tank) => clear(tank, "2026")).length} tanks, one picture.<small>${(total(tanks.filter((tank) => clear(tank, "2026")), "2026") / 1e9).toFixed(1)} billion litres</small>`,
    draw: (time) => tanks.forEach((tank, index) => clear(tank, "2026") && drawCylinder(pen, story, tank, "2026", tank["2026"].roof * ease(time * 1.1 - 0.8 - index / 90), ease(time * 1.1 - 0.6 - index / 90))),
  },
  {
    camera: harbour,
    map: "2024",
    text: () => `Two years earlier.<small>The same ${inBoth.length} tanks held ${(total(inBoth, "2024") / 1e9).toFixed(1)} billion litres, not ${(total(inBoth, "2026") / 1e9).toFixed(1)}</small>`,
    draw: (time) => inBoth.forEach((tank) => drawCylinder(pen, story, tank, "2024", mix(tank["2026"].roof, tank["2024"].roof, ease(time / 1.6 - 0.6)), 1)),
  },
];

const state = { scene: 0, since: 0, from: scenes[0].camera, shown: "2026", before: "2026" };
const still = query.has("t") ? Number(query.get("t")) : null;

function size() {
  const ratio = Math.min(devicePixelRatio, 2);
  canvas.width = innerWidth * ratio;
  canvas.height = innerHeight * ratio;
}

function camera(time) {
  const scene = scenes[state.scene];
  return mixCamera(state.from, scene.camera, ease(time / 1.8));
}

function look(view) {
  const upright = innerHeight > innerWidth;
  const scale = Math.max(canvas.width / view.width, canvas.height / view.height) ;
  const fit = Math.min(canvas.width / view.width, canvas.height / view.height);
  const zoom = view.width < 400 ? fit : upright ? scale * 0.7 : scale;
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.fillStyle = "#0f1012";
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.translate(canvas.width / 2, canvas.height / 2);
  pen.rotate((view.angle * Math.PI) / 180);
  pen.scale(zoom, zoom);
  pen.translate(-view.x, -view.y);
}

function drawMap(year, strength) {
  if (strength <= 0) return;
  pen.globalAlpha = strength;
  pen.drawImage(pictures[`harbour-${year}`], 0, 0, ...story.size);
  pen.globalAlpha = 1;
}

function drawClose(year, strength) {
  if (strength <= 0) return;
  const { at, metres } = story.example;
  pen.save();
  pen.translate(...at);
  pen.rotate((turned(year) * Math.PI) / 180);
  pen.globalAlpha = strength;
  pen.drawImage(pictures[`tank-${year}`], -metres[0] / 2, -metres[1] / 2, ...metres);
  pen.restore();
}

function frame(now) {
  const time = still ?? (now - state.since) / 1000;
  const scene = scenes[state.scene];
  look(camera(time));
  drawMap(state.before, 1);
  if (state.shown !== state.before) drawMap(state.shown, ease(time / 1.2 - 0.2));
  if (scene.close) drawClose(scene.close, state.close ? 1 : ease(time - 1));
  scene.draw?.(time);
  requestAnimationFrame(frame);
}

function go(next) {
  const target = Math.min(Math.max(next, 0), scenes.length - 1);
  const now = performance.now();
  state.from = target === state.scene ? scenes[target].camera : camera((now - state.since) / 1000);
  state.close = Boolean(scenes[state.scene].close) && target !== state.scene;
  state.before = state.shown;
  state.shown = scenes[target].map ?? "2026";
  state.scene = target;
  state.since = now;
  const { text } = scenes[target];
  caption.classList.remove("on");
  setTimeout(() => {
    caption.innerHTML = typeof text === "function" ? text() : text;
    caption.classList.add("on");
  }, 350);
}

addEventListener("resize", size);
addEventListener("keydown", (event) => {
  if (["ArrowRight", " ", "PageDown"].includes(event.key)) go(state.scene + 1);
  if (["ArrowLeft", "PageUp"].includes(event.key)) go(state.scene - 1);
  if (event.key === "Home") go(0);
  if (event.key.toLowerCase() === "r") go(state.scene);
  if (event.key.toLowerCase() === "f") document.documentElement.requestFullscreen?.();
});
addEventListener("pointerup", (event) => go(state.scene + (event.clientX < innerWidth / 3 ? -1 : 1)));

size();
go(Number(query.get("scene") ?? 0));
requestAnimationFrame(frame);
