/**
 * MV3 service worker: clicking the toolbar action icon opens the NN Dims side panel.
 */
function configureSidePanel(): void {
  if (chrome.sidePanel?.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {
      // Ignore if running in an environment where setPanelBehavior is unavailable.
    })
  }
}

chrome.runtime.onInstalled.addListener(() => {
  configureSidePanel()
})

chrome.runtime.onStartup.addListener(() => {
  configureSidePanel()
})

configureSidePanel()
