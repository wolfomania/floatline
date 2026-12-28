const ORANGE = "255, 107, 44";
const BONE = "236, 232, 225";
const FULL = Math.PI * 2;

const towards = (story, year) => {
  const angle = (story.bearing[year] * Math.PI) / 180;
  return [Math.sin(angle), -Math.cos(angle)];
};

export const place = (story, tank, year, height) => {
  const [east, south] = towards(story, year);
  const { at, layover } = tank[year];
  return [at[0] + east * layover * height, at[1] + south * layover * height];
};

const thin = (pen, pixels) => {
  const { a, b } = pen.getTransform();
  return (pixels * Math.min(devicePixelRatio, 2)) / Math.hypot(a, b);
};

export function drawMark(pen, story, [x, y, radius, lift], year, strength) {
  if (strength <= 0) return;
  const [east, south] = towards(story, year);
  pen.lineWidth = Math.min(thin(pen, 2), Math.max(thin(pen, 1), radius / 4));
  pen.strokeStyle = `rgba(${ORANGE}, ${strength})`;
  pen.beginPath();
  pen.arc(x + (east * lift) / 2, y + (south * lift) / 2, radius * (1.6 - 0.6 * strength), 0, FULL);
  pen.stroke();
}

export function drawRing(pen, story, tank, year, height, strength, label) {
  if (strength <= 0) return;
  const roof = label === "roof";
  const radius = roof ? tank.radius - story.inset : tank.radius;
  const [x, y] = place(story, tank, year, roof ? height + story.ring : height);
  const up = (story.bearing[year] * Math.PI) / 180 - Math.PI / 2;
  pen.lineWidth = thin(pen, roof ? 4 : 2.5);
  pen.strokeStyle = `rgba(${roof ? ORANGE : BONE}, .95)`;
  pen.beginPath();
  pen.arc(x, y, radius, up - Math.PI * strength, up + Math.PI * strength);
  pen.stroke();
}

const ratio = () => Math.min(devicePixelRatio, 2);

const textSize = () => Math.min(Math.max(innerWidth * 0.0135, 13), 30) * ratio();

const right = (story, year) => {
  const [east, south] = towards(story, year);
  return [-south, east];
};

const onScreen = (pen, story, tank, year, height, out) => {
  const [x, y] = place(story, tank, year, height);
  const [east, south] = right(story, year);
  return pen.getTransform().transformPoint(new DOMPoint(x + east * tank.radius * out, y + south * tank.radius * out));
};

const inScreenSpace = (pen, strength, draw) => {
  pen.save();
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.globalAlpha = strength;
  draw();
  pen.restore();
};

const write = (pen, text, x, y) => {
  pen.font = `600 ${textSize()}px Plex, "Arial Narrow", sans-serif`;
  pen.textBaseline = "middle";
  pen.shadowColor = "#0f1012";
  pen.shadowBlur = 8 * ratio();
  pen.fillStyle = `rgb(${BONE})`;
  pen.fillText(text, x, y);
  pen.fillText(text, x, y);
  pen.shadowBlur = 0;
};

export function drawLabel(pen, story, tank, year, height, text, strength) {
  if (strength <= 0) return;
  const { x, y } = onScreen(pen, story, tank, year, height, 1);
  inScreenSpace(pen, strength, () => write(pen, text, x + 8 * ratio(), y));
}

export function drawScale(pen, story, tank, year, share, strength) {
  if (strength <= 0) return;
  const out = innerHeight > innerWidth ? 1.14 : 1.3;
  const foot = onScreen(pen, story, tank, year, 0, out);
  const top = onScreen(pen, story, tank, year, tank.wall, out);
  const width = textSize() * 0.9;
  const level = foot.y + (top.y - foot.y) * share;
  inScreenSpace(pen, strength, () => {
    pen.fillStyle = "rgba(15, 16, 18, .75)";
    pen.fillRect(foot.x, top.y, width, foot.y - top.y);
    pen.fillStyle = `rgb(${ORANGE})`;
    pen.fillRect(foot.x, level, width, foot.y - level);
    pen.lineWidth = 2 * ratio();
    pen.strokeStyle = `rgb(${BONE})`;
    pen.strokeRect(foot.x, top.y, width, foot.y - top.y);
    write(pen, "top edge", foot.x + width * 1.4, top.y);
    write(pen, "roof", foot.x + width * 1.4, level);
    write(pen, "foot", foot.x + width * 1.4, foot.y);
  });
}

export function drawDisc(pen, story, tank, year, share, strength) {
  if (strength <= 0) return;
  const { x, y } = onScreen(pen, story, tank, year, tank.wall, 0);
  const { a, b } = pen.getTransform();
  const radius = Math.max(tank.radius * Math.hypot(a, b) * 1.1, 6 * ratio());
  inScreenSpace(pen, strength, () => {
    pen.beginPath();
    pen.arc(x, y, radius, 0, FULL);
    pen.fillStyle = "rgba(15, 16, 18, .8)";
    pen.fill();
    pen.save();
    pen.clip();
    pen.fillStyle = `rgb(${ORANGE})`;
    pen.fillRect(x - radius, y + radius - 2 * radius * share, 2 * radius, 2 * radius * share);
    pen.restore();
    pen.lineWidth = 1.5 * ratio();
    pen.strokeStyle = `rgb(${BONE})`;
    pen.stroke();
  });
}

export function drawUnread(pen, story, tank, year, strength) {
  if (strength <= 0) return;
  const { x, y } = onScreen(pen, story, tank, year, tank.wall, 0);
  const { a, b } = pen.getTransform();
  const radius = Math.max(tank.radius * Math.hypot(a, b) * 1.1, 6 * ratio());
  inScreenSpace(pen, strength, () => {
    pen.beginPath();
    pen.arc(x, y, radius, 0, FULL);
    pen.fillStyle = "rgba(120, 122, 126, .8)";
    pen.fill();
    pen.lineWidth = ratio();
    pen.strokeStyle = `rgb(${BONE})`;
    pen.stroke();
  });
}
