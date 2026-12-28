// The transmitter: a thin mast with a dot that keeps its size on the screen.
import * as THREE from "three";

export class Marker {
  private readonly mast = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff }));
  private readonly dot: THREE.Sprite;

  constructor(scene: THREE.Scene) {
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d")!;
    g.beginPath(); g.arc(32, 32, 27, 0, 7); g.fillStyle = "#14171b"; g.fill();
    g.beginPath(); g.arc(32, 32, 20, 0, 7); g.fillStyle = "#fff"; g.fill();
    this.dot = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), sizeAttenuation: false, depthTest: false }));
    this.dot.scale.setScalar(0.026);
    scene.add(this.mast, this.dot);
  }

  place(x: number, y: number, z: number, agl: number): void {
    this.mast.geometry.setFromPoints([new THREE.Vector3(x, y, z), new THREE.Vector3(x, y + agl, z)]);
    this.dot.position.set(x, y + agl, z);
  }
}
