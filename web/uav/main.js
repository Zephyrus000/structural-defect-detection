/** Mount the dashboard and media inspection controls on the UAV page. */
import {InspectionDashboard} from './app.js?v=settings-1';
import {mountLiveCamera} from './live-camera.js?v=settings-1';
import {mountPhotoInspection} from './photo-inspection.js?v=settings-1';
import {createReviewStore} from './review-store.js?v=webcam-1';
import {mountSettings} from './settings.js?v=settings-1';

const dashboard = new InspectionDashboard({store: createReviewStore()});
dashboard.start();
const getSettings = mountSettings(document.getElementById('settings-form'));
mountLiveCamera(document.getElementById('live-screen'), capture => dashboard.recordCapture(capture), getSettings);
mountPhotoInspection(document.getElementById('inspect-form'), {getSettings});
