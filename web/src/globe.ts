// The Moon as a sphere. Pictures come from NASA Moon Trek and get sharper as you come closer.
import * as THREE from "three";

export const R = 100;
export const TILES = "https://trek.nasa.gov/tiles/Moon/EQ/LRO_WAC_Mosaic_Global_303ppd_v02/1.0.0/default/default028mm";
const MAX_LEVEL = 8, KEEP = 260, AT_ONCE = 12;
const RAD = Math.PI / 180;

export function toVector(lat: number, lon: number, radius = 1): THREE.Vector3 {
  const c = Math.cos(lat * RAD);
  return new THREE.Vector3(c * Math.cos(lon * RAD), Math.sin(lat * RAD), -c * Math.sin(lon * RAD)).multiplyScalar(radius);
}

export function toLatLon(v: THREE.Vector3): { lat: number; lon: number } {
  const n = v.clone().normalize();
  return { lat: Math.asin(n.y) / RAD, lon: Math.atan2(-n.z, n.x) / RAD };
}

const VERTEX = `varying vec2 vUv; varying vec3 vN;
void main() { vUv = uv; vN = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const FRAGMENT = `uniform sampler2D map; uniform vec3 sun; uniform float even; varying vec2 vUv; varying vec3 vN;
void main() {
  float day = smoothstep(-0.12, 0.62, dot(normalize(vN), sun));
  float g = texture2D(map, vUv).r;
  g = pow(g, 1.05) * 1.42;
  gl_FragColor = vec4(vec3(g, g * 0.985, g * 0.96) * mix(0.03 + 0.97 * day, 1.0, even), 1.0);
}`;

interface Tile { z: number; r: number; c: number; mesh: THREE.Mesh | null; state: "new" | "wait" | "ready" | "failed"; stop: AbortController | null; used: number; centre: THREE.Vector3; radius: number }

/** A piece of the sphere between two latitudes and two longitudes. */
function patch(south: number, north: number, west: number, east: number, n: number, radius: number): THREE.BufferGeometry {
  const position: number[] = [], uv: number[] = [], index: number[] = [];
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= n; j++) {
      const p = toVector(north + ((south - north) * i) / n, west + ((east - west) * j) / n, radius);
      position.push(p.x, p.y, p.z);
      uv.push(j / n, 1 - i / n);
      if (i < n && j < n) {
        const a = i * (n + 1) + j, b = a + n + 1;
        index.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(index);
  return g;
}

export class Globe {
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(38, 1, 0.05, 2000);
  lat = 8;
  lon = 12;
  altitude = 260;
  spin = true;
  private readonly sun = { value: new THREE.Vector3(1, 0, 0) };
  private readonly even = { value: 0 };
  private readonly tiles = new Map<string, Tile>();
  private readonly loader = new THREE.TextureLoader().setCrossOrigin("anonymous");
  private loading = 0;
  private frame = 0;
  private wanted: Tile[] = [];
  private readonly frustum = new THREE.Frustum();

  constructor(base: string, private readonly changed: () => void) {
    this.loader.load(`${base}moon/moon.jpg`, (texture) => {
      const mesh = new THREE.Mesh(patch(-90, 90, -180, 180, 128, R), this.material(texture));
      this.scene.add(mesh);
      this.changed();
    });
    const stars: number[] = [];
    for (let i = 0; i < 1400; i++) {
      const v = new THREE.Vector3().randomDirection().multiplyScalar(1200);
      stars.push(v.x, v.y, v.z);
    }
    const g = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(stars, 3));
    const sky = new THREE.Points(g, new THREE.PointsMaterial({ color: 0x8c93a0, size: 1.4, sizeAttenuation: false }));
    sky.renderOrder = -1;
    this.scene.add(sky);
  }

  private material(texture: THREE.Texture): THREE.ShaderMaterial {
    texture.anisotropy = 4;
    return new THREE.ShaderMaterial({
      depthTest: false, // sharper tiles are drawn later, and the far side is culled
      vertexShader: VERTEX, fragmentShader: FRAGMENT, uniforms: { map: { value: texture }, sun: this.sun, even: this.even },
    });
  }

  private tile(z: number, r: number, c: number): Tile {
    const key = `${z}/${r}/${c}`;
    let t = this.tiles.get(key);
    if (!t) {
      const d = 180 / 2 ** z;
      const centre = toVector(90 - (r + 0.5) * d, -180 + (c + 0.5) * d, R);
      const near = Math.max(0, Math.min(Math.abs(90 - r * d), Math.abs(90 - (r + 1) * d)));
      const wide = r * d < 90 && (r + 1) * d > 90 ? 1 : Math.cos(near * RAD);
      t = { z, r, c, mesh: null, state: "new", stop: null, used: 0, centre, radius: (R * d * RAD * Math.hypot(1, wide)) / 2 };
      this.tiles.set(key, t);
    }
    t.used = this.frame;
    return t;
  }

  private async load(t: Tile): Promise<void> {
    t.state = "wait";
    t.stop = new AbortController();
    this.loading++;
    try {
      const answer = await fetch(`${TILES}/${t.z}/${t.r}/${t.c}.jpg`, { signal: t.stop.signal });
      if (!answer.ok) throw new Error(String(answer.status));
      const texture = new THREE.Texture(await createImageBitmap(await answer.blob(), { imageOrientation: "flipY" }));
      texture.flipY = false;
      texture.needsUpdate = true;
      const d = 180 / 2 ** t.z;
      t.mesh = new THREE.Mesh(patch(90 - (t.r + 1) * d, 90 - t.r * d, -180 + t.c * d, -180 + (t.c + 1) * d, 12, R), this.material(texture));
      t.mesh.renderOrder = t.z;
      this.scene.add(t.mesh);
      t.state = "ready";
    } catch {
      t.state = t.stop.signal.aborted ? "new" : "failed";
      if (t.state === "failed") setTimeout(() => { t.state = "new"; this.changed(); }, 5000); // the network may be back
    }
    this.loading--;
    this.changed();
  }

  private seen(t: Tile): boolean {
    const distance = this.camera.position.length();
    const horizon = Math.acos(Math.min(R / distance, 1));
    const angle = t.centre.angleTo(this.camera.position);
    if (angle > horizon + t.radius / R) return false;
    return this.frustum.intersectsSphere(new THREE.Sphere(t.centre, t.radius));
  }

  /** Show every loaded level, and ask only for the level that this view needs. */
  private visit(t: Tile, pixels: number): void {
    if (t.mesh) t.mesh.visible = true;
    const distance = Math.max(this.camera.position.distanceTo(t.centre) - t.radius, this.altitude * 0.9, 0.01);
    const size = ((R * Math.PI) / 2 ** t.z / distance) * pixels;
    if (size > 420 && t.z < MAX_LEVEL) {
      for (let k = 0; k < 4; k++) {
        const kid = this.tile(t.z + 1, t.r * 2 + (k >> 1), t.c * 2 + (k & 1));
        if (this.seen(kid)) this.visit(kid, pixels);
      }
    } else if (t.z > 3) this.wanted.push(t); // moon.jpg is as sharp as level 3
  }

  /** Move the camera and choose the pictures for this view. */
  update(width: number, height: number): void {
    this.frame++;
    this.camera.aspect = width / height;
    this.camera.near = Math.max(this.altitude * 0.1, 0.01);
    this.camera.position.copy(toVector(this.lat, this.lon, R + this.altitude));
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(0, 0, 0);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld();
    this.frustum.setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse));
    this.sun.value.copy(toVector(Math.min(this.lat + 18, 88), this.lon - 48));
    this.even.value = 1 - THREE.MathUtils.smoothstep(this.altitude, 12, 90);
    for (const t of this.tiles.values()) if (t.mesh) t.mesh.visible = false;
    this.wanted = [];
    const pixels = height / (2 * Math.tan((this.camera.fov * RAD) / 2));
    for (let r = 0; r < 2; r++) for (let c = 0; c < 4; c++) {
      const t = this.tile(1, r, c);
      if (this.seen(t)) this.visit(t, pixels);
    }
    for (const t of this.tiles.values()) if (t.state === "wait" && !this.wanted.includes(t)) t.stop?.abort();
    const middle = toVector(this.lat, this.lon, R);
    this.wanted.sort((a, b) => a.centre.distanceTo(middle) - b.centre.distanceTo(middle));
    for (const t of this.wanted) {
      if (this.loading >= AT_ONCE) break;
      if (t.state === "new") void this.load(t);
    }
    if (this.tiles.size > KEEP) this.forget();
  }

  private forget(): void {
    const old = [...this.tiles.entries()].filter(([, t]) => t.used < this.frame - 2 && t.state !== "wait" && t.z > 1)
      .sort((a, b) => a[1].used - b[1].used).slice(0, this.tiles.size - KEEP);
    for (const [key, t] of old) {
      if (t.mesh) {
        this.scene.remove(t.mesh);
        const m = t.mesh.material as THREE.ShaderMaterial;
        const map = m.uniforms.map.value as THREE.Texture;
        (map.image as ImageBitmap).close();
        map.dispose();
        m.dispose();
        t.mesh.geometry.dispose();
      }
      this.tiles.delete(key);
    }
  }

  /** Screen position (-1..1) to a place, or null when the pointer is off the Moon. */
  pick(x: number, y: number): { lat: number; lon: number } | null {
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(x, y), this.camera);
    const hit = ray.ray.intersectSphere(new THREE.Sphere(new THREE.Vector3(), R), new THREE.Vector3());
    return hit && toLatLon(hit);
  }

  /** A place to screen position (-1..1), or null when it is behind the horizon. */
  project(lat: number, lon: number): { x: number; y: number } | null {
    const p = toVector(lat, lon, R);
    if (p.dot(this.camera.position) / R - R < this.altitude * 0.08) return null; // a little inside the edge
    p.project(this.camera);
    return { x: p.x, y: p.y };
  }

  /** Degrees of latitude under one pixel at the centre of the view. */
  degreesPerPixel(height: number): number {
    return Math.min((this.altitude * 2 * Math.tan((this.camera.fov * RAD) / 2)) / height / R / RAD, 0.35);
  }
}
