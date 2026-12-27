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

export const litres = (tank, height, inset) => Math.PI * (tank.radius - inset) ** 2 * height * 1000;

const thin = (pen, pixels) => {
  const { a, b } = pen.getTransform();
  return (pixels * Math.min(devicePixelRatio, 2)) / Math.hypot(a, b);
};

export function drawMark(pen, story, [x, y, radius, lift], year, strength) {
  if (strength <= 0) return;
  const [east, south] = towards(story, year);
  pen.lineWidth = thin(pen, 2);
  pen.strokeStyle = `rgba(${ORANGE}, ${strength})`;
  pen.beginPath();
  pen.arc(x + (east * lift) / 2, y + (south * lift) / 2, (radius + lift / 2) * (1.6 - 0.6 * strength), 0, FULL);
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

export function drawCylinder(pen, story, tank, year, height, strength) {
  if (strength <= 0) return;
  const radius = tank.radius - story.inset;
  const up = (story.bearing[year] * Math.PI) / 180 - Math.PI / 2;
  const base = place(story, tank, year, 0);
  const roof = place(story, tank, year, height);
  const rim = place(story, tank, year, tank.wall);
  pen.globalAlpha = strength;
  pen.fillStyle = `rgba(${ORANGE}, .36)`;
  pen.beginPath();
  pen.arc(...base, radius, up + Math.PI / 2, up - Math.PI / 2);
  pen.arc(...roof, radius, up - Math.PI / 2, up + Math.PI / 2);
  pen.closePath();
  pen.fill();
  pen.fillStyle = `rgba(${ORANGE}, .44)`;
  pen.beginPath();
  pen.arc(...roof, radius, 0, FULL);
  pen.fill();
  pen.lineWidth = thin(pen, 1.5);
  pen.strokeStyle = `rgba(${BONE}, .9)`;
  pen.beginPath();
  pen.arc(...rim, tank.radius, 0, FULL);
  pen.stroke();
  pen.globalAlpha = 1;
}
