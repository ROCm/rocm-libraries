* [Db] Fixed "Cannot open database file" on Windows when the kernel cache or user database
  directory (by default under the user profile) has non-ASCII characters: SQLite databases are now
  opened with a UTF-8 path. Characters outside the system ANSI code page are not supported yet in
  these directories (environment variables, lock files).
