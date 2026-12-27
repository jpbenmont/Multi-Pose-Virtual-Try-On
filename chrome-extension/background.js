const STUDIO_BASE = "http://127.0.0.1:8001";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "posefit-tryon-image",
    title: "Try on with PoseFit Studio",
    contexts: ["image"],
  });
});

chrome.contextMenus.onClicked.addListener((info) => {
  if (info.menuItemId !== "posefit-tryon-image" || !info.srcUrl) return;
  const target = `${STUDIO_BASE}/?garment_url=${encodeURIComponent(info.srcUrl)}&mode=live`;
  chrome.tabs.create({ url: target });
});
