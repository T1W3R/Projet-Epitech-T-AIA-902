import styled from "styled-components";

export const Box1Row = 2;
export const Box1Col = 3;

export const Box1Container = styled.div`
  grid-column: 1 / span ${Box1Col};
  grid-row: 1 / span ${Box1Row};
  position: relative;
  z-index: 1;
  box-sizing: border-box;
  background: rgb(240, 0, 0);
  cursor: grab;
`;

