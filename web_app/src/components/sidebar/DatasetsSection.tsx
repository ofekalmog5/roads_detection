import { useState } from "react";

const DATASETS = [
  {
    name: "Massachusetts Roads",
    url: "https://www.cs.toronto.edu/~vmnih/data/",
    desc: "Classic and stable road segmentation dataset. Great for getting started.",
  },
  {
    name: "SpaceNet Roads",
    url: "https://spacenet.ai/datasets/",
    desc: "Large-scale dataset with high-quality road scenarios. Best for production models.",
  },
];

export default function DatasetsSection() {
  const [open, setOpen] = useState(false);

  return (
    <div className="section-panel">
      <div className="section-header" onClick={() => setOpen(!open)}>
        <span className="text-xs font-semibold text-surface-300">Datasets</span>
        <span className="text-[10px] text-surface-500">{open ? "▾" : "▸"}</span>
      </div>

      {open && (
        <div className="section-body">
          <p className="text-[10px] text-surface-500 mb-2">
            Recommended datasets for road segmentation training:
          </p>

          {DATASETS.map((ds) => (
            <div
              key={ds.name}
              className="flex items-start gap-2 p-2 rounded bg-surface-800/50 border border-surface-700/30"
            >
              <div className="flex-1">
                <p className="text-xs font-medium text-surface-200">{ds.name}</p>
                <p className="text-[10px] text-surface-400 mt-0.5">{ds.desc}</p>
              </div>
              <a
                href={ds.url}
                target="_blank"
                rel="noopener noreferrer"
                className="btn-secondary text-[10px] shrink-0"
              >
                Open
              </a>
            </div>
          ))}

          <div className="mt-2 p-2 rounded bg-surface-800/30 border border-surface-700/20">
            <p className="text-[10px] text-surface-400">
              <strong className="text-surface-300">Tip:</strong> For custom data, provide an
              Orthophoto (GeoTIFF) and a Shapefile with road vectors. Use the "Prepare Data"
              section above to generate training tiles automatically.
            </p>
          </div>

          <div className="mt-1 p-2 rounded bg-primary-900/20 border border-primary-700/30">
            <p className="text-[10px] text-primary-300">
              <strong>Model recommendation:</strong> For road detection from orthophotos with
              vector road layers, <strong>DeepLabV3-ResNet50</strong> with pretrained backbone
              is recommended for most cases. For large datasets (200+ tiles), use{" "}
              <strong>DeepLabV3-ResNet101</strong> for better accuracy.
              <strong> UNet</strong> works well for very small datasets (&lt;40 tiles).
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
