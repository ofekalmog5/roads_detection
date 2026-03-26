import FullProcessSection from "./sidebar/FullProcessSection";
import PrepareDataSection from "./sidebar/PrepareDataSection";
import TrainSection from "./sidebar/TrainSection";
import PredictSection from "./sidebar/PredictSection";
import DatasetsSection from "./sidebar/DatasetsSection";

export default function Sidebar() {
  return (
    <div className="flex flex-col gap-0.5 p-3">
      <FullProcessSection />
      <PrepareDataSection />
      <TrainSection />
      <PredictSection />
      <DatasetsSection />
    </div>
  );
}
