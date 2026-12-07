/** Mount the dashboard and media inspection controls on the UAV page. */
import {InspectionDashboard} from './app.js?v=webcam-1';
import {mountLiveCamera} from './live-camera.js?v=webcam-3';
import {mountPhotoInspection} from './photo-inspection.js';
import {createReviewStore} from './review-store.js?v=webcam-1';

const dashboard = new InspectionDashboard({store: createReviewStore()});
dashboard.start();
mountLiveCamera(document.getElementById('live-screen'), capture => dashboard.recordCapture(capture));
mountPhotoInspection(document.getElementById('inspect-form'));
