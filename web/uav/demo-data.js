/** Camera image and pixel dimensions used by the simulated flight. */
export const capture = {source: 'assets/drone-feed.webp', width: 1672, height: 941};
const TENSILE_MASK = [
  'M954 323 L965 334 978 330 989 348 991 363 998 380 996 392 1003 401 1013 399 1009 411 1015 422 1019 433 1017 446 1023 461 1017 476 1017 488 1004 506 1004 518 1009 530 1008 541 1018 560 1017 579 1027 596 1025 612 1030 627',
  'M1007 401 L1018 389 1015 370 1026 349 1030 339',
  'M1018 425 L1030 426 1044 424 1054 427 1066 419 1078 414 1095 417 1108 418 1122 425 1142 423',
  'M1022 468 L1037 472 1050 493 1064 496 1074 512 1086 516 1091 529 1101 539 1102 557 1112 582 1103 599 1099 617',
].join(' ');

/** Detected defects used in the simulation and human review demo. */
export const detections = [
  {id: 'DF-004', type: 'Tensile crack', confidence: 97.8, tone: 'amber', location: 'East · Column C3', box: [941, 308, 211, 335], crop: [795, 284, 500, 375], mask: TENSILE_MASK},
  {id: 'DF-003', type: 'Concrete spalling', confidence: 94.2, tone: 'rose', location: 'East · Column C1', box: [486, 676, 124, 63], crop: [426, 608, 240, 180], mask: 'M497 708 L511 688 525 687 535 692 544 687 558 690 570 694 580 693 592 705 598 716 588 726 569 725 557 720 546 724 528 719 515 719 507 713 Z', area: true},
  {id: 'DF-002', type: 'Corrosion', confidence: 91.6, tone: 'amber', location: 'East · Beam B4', box: [1381, 388, 96, 125], crop: [1327, 367, 199, 149], mask: 'M1401 407 L1410 401 1425 407 1434 403 1443 410 1454 413 1463 429 1465 446 1458 460 1448 467 1443 479 1431 483 1426 503 1418 501 1416 479 1407 470 1406 456 1399 447 Z', area: true},
  {id: 'DF-001', type: 'Surface crack', confidence: 86.3, tone: 'amber', location: 'East · Column C3', box: [1085, 157, 96, 52], crop: [1032, 122, 176, 132], mask: 'M1092 182 L1100 180 1108 182 1115 178 1125 183 1135 180 1143 185 1152 184 1161 193 1172 194'},
].map(defect => ({...defect, image: capture.source}));

