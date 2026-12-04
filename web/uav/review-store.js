(function () {
  "use strict";

  const databaseName = "aeroinspect-reviews";
  const labelsStore = "defect-labels";
  const detectionsStore = "detections";

  function createReviewStore() {
    let connection;

    function openDatabase() {
      if (connection) return connection;

      connection = new Promise((resolve, reject) => {
        if (!window.indexedDB) {
          reject(new Error("This browser does not provide IndexedDB."));
          return;
        }

        const request = window.indexedDB.open(databaseName, 2);
        let blocked = false;

        request.onupgradeneeded = (event) => {
          const database = request.result;
          if (event.oldVersion < 1) database.createObjectStore(labelsStore, { keyPath: "id" });
          if (event.oldVersion < 2) database.createObjectStore(detectionsStore, { keyPath: "id" });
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

  window.createReviewStore = createReviewStore;
}());
