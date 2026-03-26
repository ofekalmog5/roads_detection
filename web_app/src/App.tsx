import { useEffect } from "react";
import { StoreProvider, useAppDispatch } from "./store";
import Layout from "./components/Layout";
import { fetchDeviceInfo } from "./api/client";

function AppInit() {
  const dispatch = useAppDispatch();

  useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, []);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;

    const fetchAndSchedule = (delay: number) => {
      timer = setTimeout(async () => {
        try {
          const info = await fetchDeviceInfo();
          if (info) {
            dispatch({ type: "SET_DEVICE_INFO", info });
          }
          fetchAndSchedule(30_000);
        } catch {
          fetchAndSchedule(5_000);
        }
      }, delay);
    };

    fetchAndSchedule(0);
    return () => clearTimeout(timer);
  }, [dispatch]);

  return <Layout />;
}

export default function App() {
  return (
    <StoreProvider>
      <AppInit />
    </StoreProvider>
  );
}
