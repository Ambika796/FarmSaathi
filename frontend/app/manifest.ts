
import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    id: "/",
    name: "FarmSaathi – Smart Farming Assistant",
    short_name: "FarmSaathi",
    description:
      "Your multilingual AI-powered farming companion.",
    start_url: "/",
    scope: "/",
    display: "standalone",
    background_color: "#ffffff",
    theme_color: "#166534",
    orientation: "portrait",
    icons: [
      {
        src: "/icons/icon-192.png",
        sizes: "192x192",
        type: "image/png",
      },
      {
        src: "/icons/icon-512.png",
        sizes: "512x512",
        type: "image/png",
      },
      {
  src: "/icons/icon-maskable-512.png",
  sizes: "512x512",
  type: "image/png",
  purpose: "maskable",
},
    ],
    screenshots: [
      {
        src: "/screenshots/farmsaathi-desktop.png",
        sizes: "1905x942",
        type: "image/png",
        form_factor: "wide",
        label: "FarmSaathi desktop interface",
      },
      {
        src: "/screenshots/farmsaathi-mobile.png",
        sizes: "334x721",
        type: "image/png",
        label: "FarmSaathi mobile interface",
      },
    ],
  };
}
