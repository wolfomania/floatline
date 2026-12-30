import { drawDisc, drawLabel, drawMark, drawRing, drawScale, drawUnread } from "./draw.js";
import { ease, mixCamera } from "./motion.js";

const canvas = document.querySelector("#view");
const pen = canvas.getContext("2d");
const caption = document.querySelector("#caption");
const query = new URLSearchParams(location.search);

const version = new URL(import.meta.url).search;

const picture = async (name, mark = version) => {
  const image = new Image();
  image.src = `assets/${name}.webp${mark}`;
  await image.decode();
  return image;
};
const story = await (await fetch(`assets/story.json${version}`)).json();
const last = story.last || query.has("last") ? await (await fetch("assets/last.json", { cache: "no-cache" })).json() : null;
const names = ["harbour-2024", "harbour-2026", "tank-2024", "tank-2026"];
const pictures = Object.fromEntries(
  await Promise.all(names.map(async (name) => [name, await picture(name)])),
);
if (last) pictures.last = await picture("last", `?v=${last.built}`);

const tanks = Object.values(story.tanks);
const example = story.tanks[story.example.id];
const clear = (tank, year) => tank[year] && tank[year].roof !== null;
const turned = (year) => ((story.bearing[year] + 180) % 360) - 180;

const upright = () => innerHeight > innerWidth;
const ROOM = 130;
const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
const span = (values) => [Math.min(...values), Math.max(...values)];

function standing(spots) {
  const [cx, cy] = [0, 1].map((axis) => mean(spots.map((spot) => spot[axis])));
  const moment = (first, second) => mean(spots.map(([x, y]) => first(x - cx, y - cy) * second(x - cx, y - cy)));
  const [east, south] = [(x) => x, (_, y) => y];
  const axis = Math.atan2(2 * moment(east, south), moment(east, east) - moment(south, south)) / 2;
  const turn = Math.PI / 2 - axis - (axis < 0 ? Math.PI : 0);
  const [cos, sin] = [Math.cos(turn), Math.sin(turn)];
  const [left, right] = span(spots.map(([x, y]) => x * cos - y * sin));
  const [top, bottom] = span(spots.map(([x, y]) => x * sin + y * cos));
  const [u, v] = [(left + right) / 2, (top + bottom) / 2];
  return { x: u * cos + v * sin, y: v * cos - u * sin, width: right - left + ROOM, height: bottom - top + ROOM, angle: (turn * 180) / Math.PI };
}

const framed = (view, spots) => () => (upright() ? standing(spots) : view);
const aim = (scene) => (typeof scene.camera === "function" ? scene.camera() : scene.camera);

const harbour = { x: 1850, y: 1790, width: 3690, height: 2075, angle: 0 };
const SCREEN = 16 / 9;
function beside(found) {
  const [left, right] = span(found.map((mark) => mark[0]));
  const [top, bottom] = span(found.map((mark) => mark[1]));
  const width = Math.min(Math.max((right - left) * 1.15, (bottom - top) * 1.15 * SCREEN), last.size[0]);
  const half = [width / 2, width / SCREEN / 2];
  const [x, y] = [(left + right) / 2, (top + bottom) / 2].map((value, axis) => Math.min(Math.max(value, half[axis]), last.size[axis] - half[axis]));
  return { x, y, width, height: width / SCREEN, angle: 0 };
}

const near = (year) => ({ x: story.example.at[0], y: story.example.at[1], width: 150, height: 150, angle: -turned(year) });

const read = tanks.filter((tank) => clear(tank, "2026"));
const unread = tanks.filter((tank) => tank["2026"] && !clear(tank, "2026"));
const spots = [...story.found, ...read.map((tank) => tank["2026"].at)];
const port = framed(harbour, spots);
const { numbers } = story;

const words = (title, ...sentences) => `${title}<small>${sentences.join(" ")}</small>`;
const circles = (found, map, time) => found.forEach((mark, index) => drawMark(pen, map, mark, map.year, ease(time * 1.2 - index / 60)));
const percent = (year) => Math.round(100 * numbers[year].share);
const height = (year) => numbers[year].roof.toFixed(1);
const wall = numbers.wall.toFixed(1);
const volume = (year) => Math.round(numbers[year].litres / 1e6);

function rings(year, foot, top, roof) {
  drawRing(pen, story, example, year, 0, foot, "foot");
  drawRing(pen, story, example, year, example.wall, top, "top edge");
  drawRing(pen, story, example, year, example[year].roof, roof, "roof");
}

function gauge(year, time) {
  const shown = year === "2024" ? ease(time - 1.2) : 1;
  rings(year, shown, shown, shown);
  drawScale(pen, story, example, year, numbers[year].share * ease(time / 1.6 - 0.9), ease(time - (year === "2024" ? 1.4 : 0.6)));
}

const scenes = [
  {
    camera: framed({ ...harbour, x: 1500, y: 1120, width: 2900, height: 1630 }, spots),
    text: words("How full are these oil tanks?", "This is Rotterdam in August 2026, seen by an ICEYE radar satellite.", "Oil traders, banks and oil companies buy readings of such tank levels."),
  },
  {
    camera: port,
    text: words("Tanks found", "The models of version 1.0, trained on other ports, draw an orange circle around each tank they find."),
    draw: (time) => circles(story.found, { ...story, year: "2026" }, time),
  },
  {
    camera: near("2026"),
    close: "2026",
    text: words("One tank, measured", "The satellite is beyond the top of the picture.", "Radar shifts high points towards it, so the top edge and the roof appear moved upwards.", "The roof floats on the oil, and its shift gives the oil level.", "Aerial photos give the place and the width of the tank, and a laser survey gives the height of its wall."),
    draw: (time) => {
      rings("2026", ease(time - 1.6), ease(time - 2.6), ease(time - 3.8));
      drawLabel(pen, story, example, "2026", 0, "foot", ease(time - 2.2));
      drawLabel(pen, story, example, "2026", example.wall, "top edge", ease(time - 3.2));
      drawLabel(pen, story, example, "2026", example["2026"].roof, "roof", ease(time - 4.4));
    },
  },
  {
    camera: near("2026"),
    close: "2026",
    text: words(`${percent("2026")}% full in August 2026`, `The roof is about ${height("2026")} m up a wall of ${wall} m, so the tank holds about ${volume("2026")} million litres.`),
    draw: (time) => gauge("2026", time),
  },
  {
    camera: near("2024"),
    close: "2024",
    map: "2024",
    text: words(`${percent("2024")}% full in September 2024`, `An earlier image, taken from the other side, shows the roof of the same tank about ${height("2024")} m up the wall.`, `The tank held about ${volume("2024")} million litres.`),
    draw: (time) => gauge("2024", time),
  },
  {
    camera: port,
    text: words(
      `${numbers.count} of ${numbers.open} oil levels in August 2026`,
      "Each disc is filled as high as the oil stands in the tank.",
      `Aerial photos show an open roof on the ${numbers.open - numbers.count} grey tanks too, but the level in them cannot be read.`,
      `The levels of 2026 are not checked. In the image of 2024, ${numbers.test.within_1_m} of ${numbers.test.levels} levels were within 1 m of aerial photos.`,
    ),
    draw: (time) => {
      unread.forEach((tank) => drawUnread(pen, story, tank, "2026", ease(time * 1.1 - 1.6)));
      read.forEach((tank, index) => drawDisc(pen, story, tank, "2026", (tank["2026"].roof / tank.wall) * ease(time * 1.1 - 0.8 - index / 90), ease(time * 1.1 - 0.6 - index / 90)));
    },
  },
];

if (last) {
  const map = { bearing: { last: last.bearing }, year: "last" };
  scenes.push({
    camera: framed(beside(last.found), last.found),
    top: true,
    map: "last",
    size: last.size,
    text: last.unseen
      ? words(
          `${last.port}, unseen in training`,
          "The models of version 1.0 were not trained on this port, and the circles are drawn without a map.",
          `Of the ${last.view.tanks} mapped tanks at least 20 m wide that show in the image, ${last.view.found} are found.`,
          `A vision-language model checked the circles that match no mapped tank and judged ${last.view.wrong} of them wrong.`,
          `On the ${last.test.images} test images ${last.test.found} of ${last.test.tanks} tanks are found.`,
        )
      : words(last.port, "The same models find tanks in another port from the radar image alone, without a map."),
    draw: (time) => circles(last.found, map, time - 1),
  });
}

const state = { scene: 0, since: 0, from: aim(scenes[0]), shown: "2026", before: "2026" };
const still = query.has("t") ? Number(query.get("t")) : null;

function size() {
  const ratio = Math.min(devicePixelRatio, 2);
  canvas.width = innerWidth * ratio;
  canvas.height = innerHeight * ratio;
}

function camera(time) {
  const scene = scenes[state.scene];
  return mixCamera(state.from, aim(scene), ease(time / 1.8));
}

function look(view) {
  const scale = Math.max(canvas.width / view.width, canvas.height / view.height);
  const fit = Math.min(canvas.width / view.width, canvas.height / view.height);
  const above = Math.min(canvas.width / view.width, (canvas.height * 0.68) / view.height);
  const zoom = upright() ? above : view.width < 400 ? fit : scale;
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.fillStyle = "#0f1012";
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.translate(canvas.width / 2, canvas.height * (upright() ? 0.36 : 0.5));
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
  look(cut ? aim(scene) : camera(time));
  drawMap(cut ? state.shown : state.before, 1);
  if (!cut && state.shown !== state.before) drawMap(state.shown, ease(time / 1.2 - 0.2));
  if (scene.close) {
    if (state.close && state.close !== scene.close) drawClose(state.close, 1);
    drawClose(scene.close, state.close ? (state.close === scene.close ? 1 : ease(time / 1.2 - 0.2)) : ease(time - 1));
  }
  scene.draw?.(time);
  requestAnimationFrame(frame);
}

function go(next) {
  const target = Math.min(Math.max(next, 0), scenes.length - 1);
  const now = performance.now();
  state.from = target === state.scene ? aim(scenes[target]) : camera((now - state.since) / 1000);
  state.close = target === state.scene ? null : scenes[state.scene].close;
  state.before = state.shown;
  state.shown = scenes[target].map ?? "2026";
  state.scene = target;
  state.since = now;
  const { text, top } = scenes[target];
  caption.classList.remove("on");
  setTimeout(() => {
    caption.innerHTML = typeof text === "function" ? text() : text;
    caption.classList.add("on");
    document.body.classList.toggle("top", Boolean(top));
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
