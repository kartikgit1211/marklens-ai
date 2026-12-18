# MARKLENS AI — Database Design & ER Diagram

Default database: **SQLite** (`instance/marklens.db`) via SQLAlchemy 2.x ORM and Flask-Migrate (`Alembic`), with **MySQL** compatibility via `DATABASE_URL`.

---

## 1. Entity-Relationship Diagram

```mermaid
erDiagram
    users ||--o{ uploaded_images : uploads
    users ||--o{ detection_history : logs
    users ||--o{ audit_log : triggers
    uploaded_images ||--o{ detection_results : yields
    detection_results ||--o{ similarity_results : ranks
    trademarks ||--o{ similarity_results : matched_against

    users {
        int id PK
        string email UK
        string password_hash
        string full_name
        string role "USER or ADMIN"
        bool is_active
        datetime created_at
    }

    trademarks {
        int id PK
        string brand_name
        string image_path
        string registration_number UK
        string owner
        string category
        string nice_classes "comma-separated or JSON e.g. [25]"
        string status "SAMPLE | Active | Pending"
        date registration_date
        text goods_services
        bool is_sample
        blob embedding_vector "cached float32 bytes"
        datetime created_at
    }

    uploaded_images {
        int id PK
        int user_id FK
        string original_filename
        string storage_path
        string sha256
        int width
        int height
        string target_nice_classes
        datetime created_at
    }

    detection_results {
        int id PK
        int uploaded_image_id FK
        int logo_index
        float bbox_x1
        float bbox_y1
        float bbox_x2
        float bbox_y2
        float detection_confidence
        string crop_path
        string predicted_brand
        float identification_confidence
        string ocr_text
        bool is_demo_output
        datetime created_at
    }

    similarity_results {
        int id PK
        int detection_result_id FK
        int trademark_id FK
        int rank
        float visual_score
        float text_score
        float class_score
        float combined_score
        string band "Low | Moderate | High"
        bool is_duplicate_flag
    }

    detection_history {
        int id PK
        int user_id FK
        int uploaded_image_id FK
        int logos_found
        float top_similarity_score
        string summary_note
        datetime created_at
    }

    audit_log {
        int id PK
        int actor_user_id FK
        string actor_role
        string action
        string resource_type
        string resource_id
        text details_json
        string ip_address
        datetime created_at
    }
```

---

## 2. Constraints & Indexes
- **Single `users` Table:** Uses `role` (`"USER"` or `"ADMIN"`) with `CHECK` constraint; no separate `admins` table.
- **Indexes:**
  - `users.email` (unique)
  - `trademarks(brand_name)`, `trademarks(category)`, `trademarks(is_sample)`
  - `uploaded_images(user_id, created_at)` for fast user-scoped history & ownership filtering
  - `detection_results(uploaded_image_id)`
  - `similarity_results(detection_result_id, rank)`
  - `audit_log(actor_user_id, created_at)` and `audit_log(action)`
- **Cascade Rules:** Deleting an `uploaded_image` cascades to `detection_results`, `similarity_results`, and `detection_history` (and service layer deletes stored files under `instance/uploads/` and `instance/crops/`).
