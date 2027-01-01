const mysql = require('mysql2/promise');

let pool = null;
let activeDbName = null;

function getDbConfig() {
  return {
    host: process.env.DB_HOST || '127.0.0.1',
    port: Number.parseInt(process.env.DB_PORT || '3306', 10),
    user: process.env.DB_USER || 'root',
    password: process.env.DB_PASSWORD ?? '',
    database: process.env.DB_NAME || 'smart_mobility_simple'
  };
}

async function initDB(dbNameOverride) {
  if (pool) return pool;

  const cfg = getDbConfig();
  const dbName = dbNameOverride || cfg.database;
  const safeName = dbName.replace(/`/g, '``');

  // Ensure the target database exists before opening the connection pool.
  const conn = await mysql.createConnection({
    host: cfg.host,
    port: cfg.port,
    user: cfg.user,
    password: cfg.password,
    timezone: 'Z',
    allowPublicKeyRetrieval: true
  });
  try {
    await conn.query(
      `CREATE DATABASE IF NOT EXISTS \`${safeName}\` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci`
    );
  } finally {
    await conn.end();
  }

  pool = mysql.createPool({
    host: cfg.host,
    port: cfg.port,
    user: cfg.user,
    password: cfg.password,
    database: dbName,
    waitForConnections: true,
    connectionLimit: 10,
    dateStrings: ['DATE'],
    timezone: 'Z',
    allowPublicKeyRetrieval: true
  });
  activeDbName = dbName;

  await pool.query(`
    CREATE TABLE IF NOT EXISTS users (
      id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
      name VARCHAR(100) NOT NULL,
      email VARCHAR(254) NOT NULL UNIQUE,
      role ENUM('Admin', 'Operator', 'Rider') NOT NULL DEFAULT 'Rider',
      is_active TINYINT(1) NOT NULL DEFAULT 1,
      created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
      updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  `);

  await pool.query(`
    CREATE TABLE IF NOT EXISTS predictions (
      id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
      user_id BIGINT UNSIGNED NOT NULL,
      title VARCHAR(150) NOT NULL DEFAULT '',
      notes TEXT NOT NULL,
      target_date DATE NOT NULL,
      target_hour TINYINT UNSIGNED NOT NULL,
      latitude DECIMAL(9,6) NULL,
      longitude DECIMAL(9,6) NULL,
      predicted_trips DECIMAL(10,2) NOT NULL,
      demand_profile VARCHAR(64) NOT NULL,
      recommendation VARCHAR(80) NOT NULL,
      input_json JSON NOT NULL,
      response_json JSON NOT NULL,
      created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
      updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
      CONSTRAINT fk_predictions_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE RESTRICT
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  `);

  await seedDefaultUsers();
  return pool;
}

async function seedDefaultUsers() {
  const defaults = [
    ['System Administrator', 'admin@local.test', 'Admin', 1],
    ['Fleet Operator', 'operator@local.test', 'Operator', 1],
    ['City Rider', 'rider@local.test', 'Rider', 1]
  ];
  await pool.query(
    'INSERT IGNORE INTO users (name, email, role, is_active) VALUES ?',
    [defaults]
  );
}

function getPool() {
  if (!pool) throw new Error('Database not initialized. Call initDB() first.');
  return pool;
}

async function query(sql, params = []) {
  const [rows] = await getPool().query(sql, params);
  return rows;
}

async function closeDB() {
  if (pool) {
    const closing = pool;
    pool = null;
    activeDbName = null;
    await closing.end();
  }
}

async function getDatabaseHealth() {
  if (!pool) return { connected: false, engine: 'mysql', state: 'disconnected' };
  try {
    await pool.query('SELECT 1');
    return { connected: true, engine: 'mysql', database: activeDbName, state: 'connected' };
  } catch {
    return { connected: false, engine: 'mysql', state: 'error' };
  }
}

module.exports = {
  initDB,
  seedDefaultUsers,
  getPool,
  query,
  closeDB,
  getDatabaseHealth
};
