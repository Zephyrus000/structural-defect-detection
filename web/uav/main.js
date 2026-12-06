/** Mount the dashboard and media inspection controls on the UAV page. */
import {InspectionDashboard} from './app.js';
import {capture, detections} from './demo-data.js';
import {mountPhotoInspection} from './photo-inspection.js';
import {createReviewStore} from './review-store.js';
import {mountSavedDefects} from './saved-defects.js';

new InspectionDashboard({capture, fixtures: detections, store: createReviewStore()}).start();
mountPhotoInspection(document.getElementById('inspect-form'));
mountSavedDefects();
