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
const last = story.last || query.has("last") ? await (await fetch("assets/last.json")).json() : null;
const names = ["harbour-2024", "harbour-2026", "tank-2026", ...(last ? ["last"] : [])];
const pictures = Object.fromEntries(
  await Promise.all(names.map(async (name) => [name, await picture(name)])),
);

const tanks = Object.values(story.tanks);
const example = story.tanks[story.example.id];
const clear = (tank, year) => tank[year] && tank[year].roof !== null;
const inBoth = tanks.filter((tank) => clear(tank, "2024") && clear(tank, "2026"));
const total = (chosen, year) => chosen.reduce((sum, tank) => sum + litres(tank, tank[year].roof, story.inset), 0);
const turned = (year) => ((story.bearing[year] + 180) % 360) - 180;

const upright = () => innerHeight > innerWidth;
const middle = (values) => values.toSorted((a, b) => a - b)[Math.floor(values.length / 2)];
const centred = (view, spots) => (upright() ? { ...view, x: middle(spots) } : view);

const harbour = { x: 1850, y: 1790, width: 3690, height: 2075, angle: 0 };
const near = (year) => ({ x: story.example.at[0], y: story.example.at[1], width: 150, height: 150, angle: -turned(year) });

const millions = (value) => Math.round(value / 1e7) * 10;
const billions = (value) => (value / 1e9).toFixed(1);
const read = tanks.filter((tank) => clear(tank, "2026"));
const port = centred(harbour, read.map((tank) => tank["2026"].at[0]));
const stored = total(read, "2026");
const room = read.reduce((sum, tank) => sum + litres(tank, tank.wall, story.inset), 0);
const roof = example["2026"].roof;
const before = millions(total(inBoth, "2024"));
const after = millions(total(inBoth, "2026"));

const words = (title, ...sentences) => `${title}<small>${sentences.join(" ")}</small>`;
const circles = (found, map, time) => found.forEach((mark, index) => drawMark(pen, map, mark, map.year, ease(time * 1.2 - index / 60)));
const levels = (chosen, year, height, time) => chosen.forEach((tank, index) => drawCylinder(pen, story, tank, year, height(tank) * ease(time * 1.1 - 0.8 - index / 90), ease(time * 1.1 - 0.6 - index / 90)));

const scenes = [
  {
    camera: { ...harbour, x: 1500, y: 1120, width: 2900, height: 1630 },
    text: words("Rotterdam oil port, August 2026", "An ICEYE satellite took this radar image.", "Radar works at night and through clouds."),
  },
  {
    camera: port,
    text: words("Tanks found", "A model trained on other ports draws an orange circle around each tank it finds."),
    draw: (time) => circles(story.found, { ...story, year: "2026" }, time),
  },
  {
    camera: near("2026"),
    close: "2026",
    text: words("One tank, measured", "The foot of the wall, its top edge and the roof each show up as a ring.", "The roof floats on the oil, so the orange ring gives the oil level.", "A public map gives the position and width of the tank."),
    draw: (time) => {
      drawRing(pen, story, example, "2026", 0, ease(time - 1.6), "ground");
      drawRing(pen, story, example, "2026", example.wall, ease(time - 2.6), "top edge");
      drawRing(pen, story, example, "2026", roof, ease(time - 3.8), "roof");
    },
  },
  {
    camera: near("2026"),
    close: "2026",
    text: words(`${Math.round((100 * roof) / example.wall)}% full`, `The roof is ${roof} m up a wall of ${example.wall} m.`, `The tank holds about ${(litres(example, roof, story.inset) / 1e6).toFixed(1)} million litres of oil.`, "No public record of the real volume exists to check this against."),
    draw: (time) => drawCylinder(pen, story, example, "2026", roof * ease(time / 1.8 - 0.3), 1),
  },
  {
    camera: port,
    text: words(`${read.length} tanks, ${Math.round((100 * stored) / room)}% full`, `The same measurement on every tank that shows its roof adds up to about ${billions(stored)} billion litres, out of ${billions(room)} billion that fit.`, story.fixed ? `A laser survey shows a fixed roof on ${story.fixed} of these tanks, where the reading is wrong.` : ""),
    draw: (time) => levels(read, "2026", (tank) => tank["2026"].roof, time),
  },
  {
    camera: port,
    map: "2024",
    text: words(`September 2024: ${before} million litres`, `An earlier ICEYE image shows the same port.`, `The total covers the ${inBoth.length} tanks whose roof can be read in both images.`),
    draw: (time) => inBoth.forEach((tank) => drawCylinder(pen, story, tank, "2024", mix(tank["2026"].roof, tank["2024"].roof, ease(time / 1.6 - 0.6)), 1)),
  },
  {
    camera: port,
    text: words(`August 2026: ${after} million litres`, `The same ${inBoth.length} tanks, 23 months later, hold about ${Math.abs(before - after)} million litres ${after < before ? "less" : "more"}.`),
    draw: (time) => inBoth.forEach((tank) => drawCylinder(pen, story, tank, "2026", mix(tank["2024"].roof, tank["2026"].roof, ease(time / 1.6 - 0.6)), 1)),
  },
];

if (last) {
  const map = { bearing: { last: last.bearing }, year: "last" };
  scenes.push({
    camera: centred(last.camera, last.found.map((mark) => mark[0])),
    map: "last",
    size: last.size,
    text: last.unseen
      ? words(`${last.port}, a port never seen`, "No model was trained on this port.", "The tanks are found from the radar image alone, without a map.")
      : words(last.port, "The same model finds tanks in another port from the radar image alone, without a map."),
    draw: (time) => circles(last.found, map, time - 1),
  });
}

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
  const scale = Math.max(canvas.width / view.width, canvas.height / view.height) ;
  const fit = Math.min(canvas.width / view.width, canvas.height / view.height);
  const zoom = view.width < 400 ? fit : upright() ? scale * 0.58 : scale;
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.fillStyle = "#0f1012";
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.translate(canvas.width / 2, canvas.height * (upright() ? 0.42 : 0.5));
  pen.rotate((view.angle * Math.PI) / 180);
  pen.scale(zoom, zoom);
  pen.translate(-view.x, -view.y);
}

function drawMap(year, strength) {
  if (strength <= 0) return;
  pen.globalAlpha = strength;
  if (year === "last") pen.drawImage(pictures.last, 0, 0, ...last.size);
  else pen.drawImage(pictures[`harbour-${year}`], 0, 0, ...story.size);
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
  const cut = state.shown !== state.before && [state.shown, state.before].includes("last");
  look(cut ? scene.camera : camera(time));
  drawMap(cut ? state.shown : state.before, 1);
  if (!cut && state.shown !== state.before) drawMap(state.shown, ease(time / 1.2 - 0.2));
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
addEventListener("pointerup", (event) => event.button === 0 && go(state.scene + (event.clientX < innerWidth / 3 ? -1 : 1)));

size();
go(Number(query.get("scene") ?? 0));
requestAnimationFrame(frame);
