const labelsStore = "defect-labels";
const detectionsStore = "detections";
const capturesStore = "camera-captures";
export const captureLimit = 30;

/** Store inspection records in an IndexedDB database. */
export function createReviewStore({databaseName = "aeroinspect-reviews", getIndexedDB = () => window.indexedDB} = {}) {
  let connection;

  function openDatabase() {
    if (connection) return connection;

    connection = new Promise((resolve, reject) => {
      const indexedDB = getIndexedDB();
      if (!indexedDB) {
        reject(new Error("This browser does not provide IndexedDB."));
        return;
      }

      const request = indexedDB.open(databaseName, 3);
      let blocked = false;

      request.onupgradeneeded = (event) => {
        const database = request.result;
        if (event.oldVersion < 1) database.createObjectStore(labelsStore, { keyPath: "id" });
        if (event.oldVersion < 2) database.createObjectStore(detectionsStore, { keyPath: "id" });
        if (event.oldVersion < 3) {
          database.createObjectStore(capturesStore, { keyPath: "id" }).createIndex("capturedAt", "capturedAt");
        }
      };
      request.onblocked = () => {
        blocked = true;
        reject(new Error("Another tab is blocking the review database."));
      };
      request.onerror = () => reject(request.error);
      request.onsuccess = () => {
        const database = request.result;
        if (blocked) {
          database.close();
          return;
        }

        database.onversionchange = () => {
          database.close();
          connection = undefined;
        };
        database.onclose = () => { connection = undefined; };
        resolve(database);
      };
    }).catch((error) => {
      connection = undefined;
      throw error;
    });

    return connection;
  }

  async function transact(storeName, mode, operation) {
    const database = await openDatabase();
    return new Promise((resolve, reject) => {
      const transaction = database.transaction(storeName, mode);
      let result;
      transaction.oncomplete = () => resolve(result);
      transaction.onabort = () => reject(transaction.error ?? new Error("The inspection data transaction was aborted."));

      try {
        operation(transaction.objectStore(storeName), (value) => { result = value; });
      } catch (error) {
        reject(error);
        transaction.abort();
      }
    });
  }

  return {
    saveCapture(capture) {
      return transact(capturesStore, "readwrite", (store) => {
        store.put(capture);
        let count = 0;
        const request = store.index("capturedAt").openCursor(null, "prev");
        request.onsuccess = () => {
          const cursor = request.result;
          if (!cursor) return;
          if (++count > captureLimit) cursor.delete();
          cursor.continue();
        };
      });
    },

    listCaptures() {
      return transact(capturesStore, "readonly", (store, setResult) => {
        const request = store.getAll();
        request.onsuccess = () => setResult(request.result);
      });
    },

    async seedDetections(records) {
      if (!Array.isArray(records) || records.some((record) => typeof record?.id !== "string" || !record.id.trim())) {
        throw new TypeError("Each detection must have a defect ID.");
      }

      await transact(detectionsStore, "readwrite", (store) => {
        for (const record of records) store.put(record);
      });
    },

    listDetections() {
      return transact(detectionsStore, "readonly", (store, setResult) => {
        const request = store.getAll();
        request.onsuccess = () => setResult(request.result);
      });
    },

    listRejected() {
      return transact(labelsStore, "readonly", (store, setResult) => {
        const request = store.getAll();
        request.onsuccess = () => {
          const rejected = request.result.filter((record) => record.label === "reject");
          setResult(rejected.map((record) => record.id));
        };
      });
    },

    async reject(id) {
      if (typeof id !== "string" || !id.trim()) throw new TypeError("A defect ID is required.");

      await transact(labelsStore, "readwrite", (store) => {
        const request = store.get(id);
        request.onsuccess = () => {
          if (request.result?.label === "reject") return;
          store.put({ id, label: "reject", updatedAt: new Date().toISOString() });
        };
      });
    },
  };
}
