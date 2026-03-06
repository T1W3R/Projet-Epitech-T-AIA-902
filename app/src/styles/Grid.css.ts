import styled from "styled-components";

export const GridContainer = styled.div<{
  $cols: number;
  $rows: number;
  $isPortrait: boolean;
}>`
  display: grid;
  grid-template-columns: repeat(
    ${({ $cols }) => $cols},
    ${({ $isPortrait }) => ($isPortrait ? "10vw" : "10vh")}
  );
  grid-template-rows: repeat(
    ${({ $rows }) => $rows},
    ${({ $isPortrait }) => ($isPortrait ? "10vw" : "10vh")}
  );
  width: fit-content;
  height: fit-content;
  margin: auto;
`;

export const GridCell = styled.div`
  box-sizing: border-box;
  min-width: 0;
  min-height: 0;
  border: 1px solid rgba(255, 255, 255, 0.1);
`;
