import type { SampleScene } from "../types/inference";

export const SAMPLE_SCENES: SampleScene[] = [
  {
    id: "case-study-1",
    title: "Clustered Lateral Participation",
    subtitle: "High school classroom · Lateral hand-raising vs passive central rows",
    imagePath: "/src/assets/images/classroom_hand_raising_1795679061419.jpg",
    paperContext:
      "Mirrors Paper Section IV-C Case Study 1: students on lateral rows raise hands actively while central rows remain quiet.",
  },
  {
    id: "case-study-2",
    title: "Balanced Reading & Writing",
    subtitle: "Seminar table · Mixed reading, note-taking, and targeted hand-raising",
    imagePath: "/src/assets/images/classroom_reading_writing_1795679061530.jpg",
    paperContext:
      "Mirrors Paper Section IV-C Case Study 2: simultaneous hand-raising, textbook reading, and note writing across seats.",
  },
  {
    id: "case-study-3",
    title: "Large Lecture Hall Mixed Focus",
    subtitle: "Tiered lecture hall · Front/mid active note-taking vs back-row passivity",
    imagePath: "/src/assets/images/classroom_lecture_mixed_1795679062277.jpg",
    paperContext:
      "Tests multi-scale detection across front-row and back-row students under dense occlusion and varied viewpoints.",
  },
];
