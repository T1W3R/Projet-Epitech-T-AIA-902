import { useIsPortrait } from "../hooks/useIsPortrait";
import { useGridCount } from "../hooks/useGridCount";
import { GridCell, GridContainer } from "../styles/Grid.css.ts";
import { Box1Col, Box1Row } from "../styles/Box1.css.ts";
import { Box1 } from "./Box1";
export const Grid = () => {
  const isPortrait = useIsPortrait();
  const { cols, rows } = useGridCount();

  const cellCount = cols * rows - Box1Row * Box1Col;

  return (
    <GridContainer
      $cols={cols}
      $rows={rows}
      $isPortrait={isPortrait}
    >
      {Array.from({ length: cellCount }, (_, i) => (
        <GridCell key={i} />
      ))}
      <Box1 />
    </GridContainer>
  );
};