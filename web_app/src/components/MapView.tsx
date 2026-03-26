import { useCallback, useEffect, useRef, useState } from "react";
import { MapContainer, ImageOverlay, useMap } from "react-leaflet";
import { useAppState } from "../store";

const DEFAULT_CENTER: [number, number] = [31.5, 34.8];
const DEFAULT_ZOOM = 8;

// World bounds for the offline base map (Natural Earth, WGS84)
const WORLD_BOUNDS: [[number, number], [number, number]] = [[-90, -180], [90, 180]];

function BaseMap() {
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/base-map")
      .then((r) => {
        if (r.ok) return r.blob();
        throw new Error("Failed to load base map");
      })
      .then((blob) => setUrl(URL.createObjectURL(blob)))
      .catch(() => {});
  }, []);

  if (!url) return null;
  return <ImageOverlay url={url} bounds={WORLD_BOUNDS} opacity={1} />;
}

function MapLayers() {
  const { mapLayers } = useAppState();
  const map = useMap();
  const fittedRef = useRef(false);

  useEffect(() => {
    if (!fittedRef.current && mapLayers.length > 0) {
      const layer = mapLayers.find((l) => l.bounds);
      if (layer?.bounds) {
        map.fitBounds(layer.bounds, { padding: [20, 20] });
        fittedRef.current = true;
      }
    }
  }, [mapLayers, map]);

  return (
    <>
      {mapLayers.map(
        (layer) =>
          layer.visible &&
          layer.bounds && (
            <ImageOverlay
              key={layer.id}
              url={layer.url}
              bounds={layer.bounds}
              opacity={layer.opacity}
            />
          )
      )}
    </>
  );
}

function FitViewButton() {
  const { mapLayers } = useAppState();
  const map = useMap();

  const handleFit = useCallback(() => {
    // Find the tightest bounds that cover all visible layers
    const visibleWithBounds = mapLayers.filter((l) => l.visible && l.bounds);
    if (visibleWithBounds.length === 0) {
      // No layers with bounds — fit to world
      map.fitWorld({ padding: [20, 20] });
      return;
    }

    let minLat = 90, maxLat = -90, minLng = 180, maxLng = -180;
    for (const layer of visibleWithBounds) {
      const [[s, w], [n, e]] = layer.bounds!;
      minLat = Math.min(minLat, s);
      maxLat = Math.max(maxLat, n);
      minLng = Math.min(minLng, w);
      maxLng = Math.max(maxLng, e);
    }
    map.fitBounds(
      [[minLat, minLng], [maxLat, maxLng]],
      { padding: [20, 20], maxZoom: 18 },
    );
  }, [map, mapLayers]);

  return (
    <div className="leaflet-top leaflet-right" style={{ zIndex: 1000 }}>
      <div className="leaflet-control leaflet-bar">
        <a
          href="#"
          role="button"
          title="Fit view to all layers"
          onClick={(e) => { e.preventDefault(); handleFit(); }}
          style={{
            width: 30,
            height: 30,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontSize: 16,
            fontWeight: "bold",
            textDecoration: "none",
            color: "#333",
            backgroundColor: "white",
          }}
        >
          ⊞
        </a>
      </div>
    </div>
  );
}

export default function MapView() {
  return (
    <MapContainer
      center={DEFAULT_CENTER}
      zoom={DEFAULT_ZOOM}
      className="w-full h-full"
      zoomControl={true}
      preferCanvas={true}
    >
      <BaseMap />
      <MapLayers />
      <FitViewButton />
    </MapContainer>
  );
}
