function initProb3D(containerId, probs) {
  const container = document.getElementById(containerId);
  const width = container.clientWidth;
  const height = container.clientHeight || 320;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(width, height);
  container.innerHTML = "";
  container.appendChild(renderer.domElement);
  const light = new THREE.DirectionalLight(0xffffff, 1);
  light.position.set(3, 5, 7);
  scene.add(light);
  const ambient = new THREE.AmbientLight(0x404040);
  scene.add(ambient);
  const labels = Object.keys(probs);
  const values = labels.map((k) => probs[k]);
  const spacing = 1.5;
  const maxH = 3;
  const group = new THREE.Group();
  labels.forEach((label, i) => {
    const h = Math.max(0.02, values[i] * maxH);
    const geom = new THREE.BoxGeometry(0.8, h, 0.8);
    const color = i === 0 ? 0x2a9d8f : i === 1 ? 0xe9c46a : 0xf4a261;
    const mat = new THREE.MeshPhongMaterial({ color });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.position.set(i * spacing - ((labels.length - 1) * spacing) / 2, h / 2, 0);
    group.add(mesh);
  });
  scene.add(group);
  const grid = new THREE.GridHelper(10, 10, 0x888888, 0xcccccc);
  grid.rotation.x = Math.PI / 2;
  scene.add(grid);
  camera.position.set(0, 2.5, 6);
  camera.lookAt(0, 0.5, 0);
  let t = 0;
  function animate() {
    t += 0.01;
    group.rotation.y = Math.sin(t) * 0.1;
    renderer.render(scene, camera);
    requestAnimationFrame(animate);
  }
  animate();
  window.addEventListener("resize", () => {
    const w = container.clientWidth;
    const h = container.clientHeight || 320;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });
}
