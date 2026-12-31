"use strict";

// Each pair is a saved experiment at the specified sigma, for the same input.
const noiseSamples = [
  {sigma: "0.02", folder: "0_02"},
  {sigma: "0.05", folder: "0_05"},
  {sigma: "0.10", folder: "0_10"},
  {sigma: "0.50", folder: "0_50"},
  {sigma: "1.00", folder: "1_00"}
];
const noiseSlider = document.getElementById("noise-scale");
const noiseValue = document.getElementById("noise-value");
const isoImage = document.getElementById("noise-iso");
const manifoldImage = document.getElementById("noise-manifold");
const segIsoImage = document.getElementById("noise-seg-iso");
const segManifoldImage = document.getElementById("noise-seg-manifold");

function updateNoise() {
  const sample = noiseSamples[Number(noiseSlider.value)];
  if (!sample) return;
  noiseValue.textContent = `σ = ${sample.sigma}`;
  noiseSlider.setAttribute("aria-valuetext", `Noise scale sigma ${sample.sigma}`);
  isoImage.src = `assets/noise/${sample.folder}/isotropic.png`;
  manifoldImage.src = `assets/noise/${sample.folder}/manifold.png`;
  segIsoImage.src = `assets/noise/${sample.folder}/segmentation_isotropic_mask.png`;
  segManifoldImage.src = `assets/noise/${sample.folder}/segmentation_manifold_mask.png`;
  segIsoImage.alt = `Certified segmentation mask using isotropic smoothing at sigma ${sample.sigma}`;
  segManifoldImage.alt = `Certified segmentation mask using manifold smoothing at sigma ${sample.sigma}`;
  isoImage.alt = `CelebA image perturbed with isotropic noise at sigma ${sample.sigma}`;
  manifoldImage.alt = `CelebA image perturbed with manifold noise at sigma ${sample.sigma}`;
}
noiseSlider.addEventListener("input", updateNoise);
updateNoise();

const copyButton = document.getElementById("copy-citation");
copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(document.getElementById("bibtex").textContent);
    copyButton.textContent = "Copied";
    setTimeout(() => { copyButton.textContent = "Copy"; }, 2000);
  } catch (_) {
    copyButton.textContent = "Select text to copy";
  }
});

// Show the optional input image as soon as the user adds it.
const conceptImage = document.querySelector(".concept-input-image");
if (conceptImage) {
  const showConceptImage = () => {
    if (conceptImage.naturalWidth) {
      conceptImage.hidden = false;
      document.querySelector(".concept-image-placeholder").hidden = true;
    }
  };
  conceptImage.addEventListener("load", showConceptImage);
  if (conceptImage.complete) showConceptImage();
}

// Keep the section navigation in sync with scrolling and keyboard navigation.
const navLinks = [...document.querySelectorAll('.bookmarks a[href^="#"]')].filter(link => link.getAttribute('href') !== '#top');
const navSections = navLinks.map(link => document.querySelector(link.getAttribute('href'))).filter(Boolean);
function updateSectionNav() {
  const marker = window.innerHeight * 0.35;
  let current = null;
  for (const section of navSections) {
    if (section.getBoundingClientRect().top <= marker) current = section.id;
  }
  if ((window.innerHeight + window.scrollY) >= document.documentElement.scrollHeight - 4 && navSections.length) current = navSections[navSections.length - 1].id;
  for (const link of navLinks) {
    const active = link.getAttribute('href') === `#${current}`;
    link.classList.toggle('active', active);
    if (active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll', updateSectionNav, { passive: true });
window.addEventListener('resize', updateSectionNav);
updateSectionNav();
