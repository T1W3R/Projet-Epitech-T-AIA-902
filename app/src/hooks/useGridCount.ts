import { useEffect, useState } from "react";
import { useIsPortrait } from "./useIsPortrait";

const COLUMNS_PORTRAIT = 10;
const ROWS_LANDSCAPE = 10;

export const useGridCount = (): { cols: number; rows: number } => {
  const isPortrait = useIsPortrait();
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const update = () =>
      setDimensions({
        width: window.innerWidth,
        height: window.innerHeight,
      });

    update();
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, []);

  if (dimensions.width <= 0 || dimensions.height <= 0) {
    return {
      cols: isPortrait ? COLUMNS_PORTRAIT : 1,
      rows: isPortrait ? 1 : ROWS_LANDSCAPE,
    };
  }

  if (isPortrait) {
    const rows = Math.max(
      1,
      Math.floor((COLUMNS_PORTRAIT * dimensions.height) / dimensions.width)
    );
    return { cols: COLUMNS_PORTRAIT, rows };
  }

  const cols = Math.max(
    1,
    Math.floor((ROWS_LANDSCAPE * dimensions.width) / dimensions.height)
  );
  return { cols, rows: ROWS_LANDSCAPE };
};
