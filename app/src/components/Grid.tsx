import { useIsPortrait } from "../hooks/useIsPortrait";
import { useGridCount } from "../hooks/useGridCount";
import { GridContainer, GridCell } from "../styles/Grid.css.ts";

export const Grid = () => {
  const isPortrait = useIsPortrait();
  const { cols, rows } = useGridCount();

  return (
    <GridContainer
      $cols={cols}
      $rows={rows}
      $isPortrait={isPortrait}
      role="grid"
    >
      {Array.from({ length: cols * rows }, (_, i) => (
        <GridCell key={i} role="gridcell" />
      ))}
    </GridContainer>
  );
};
