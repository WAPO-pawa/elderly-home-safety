import sqlite3
import time
from typing import List, Tuple, Optional

class SQLFaceDB:
    def __init__(self, db_path = "face.db"):
        self.db_path = db_path
        self._create_table()

    def _create_table(self):
        # 创建用户表
        conn = None
        cursor = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            create_table_sql = 'create table user(id integer primary key,  user_name TEXT, ctime TEXT, features TEXT)'
            cursor.execute(create_table_sql)
            conn.commit()
        except Exception as e:
            if str(e) == 'table user already exists':
                return False
            else:
                print(f"建表失败: {str(e)}")
                return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def register_user(self, user_name, feature):
        # 注册用户表
        conn = None
        cursor = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            # 生成注册时间
            create_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            # 将特征向量转为字符串存储
            feature_str = str(feature)
            # 参数插入
            insert_sql = 'insert into user (user_name, ctime, features) values ("{}", "{}","{}")'.format(user_name, create_time, feature)
            cursor.execute(insert_sql)
            conn.commit()
            print(f"用户 [{user_name}] 注册成功")
            return True

        except Exception as e:
            print(f"注册失败: {str(e)}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def get_all_users(self):
        # 获取全部用户信息
        conn = None
        cursor = None
        users = []
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            # 按注册时间倒序查询
            query_sql = "SELECT * FROM user ORDER BY id DESC;"
            cursor.execute(query_sql)
            # 调用 fetchall() 获取查询结果
            users = cursor.fetchall()
            return users
        except Exception as e:
            print(f"查询用户失败: {str(e)}")
            return []
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def print_all_users(self):
        # 打印所有已注册的用户
        users = self.get_all_users()
        if not users:
            print("数据库中暂无注册用户")
            return

        print("\n===== 已注册用户列表 =====")
        for idx, user in enumerate(users, 1):
            user_id, user_name, ctime, _ = user
            print(f"{idx}. 用户名: {user_name} | 注册时间: {ctime}")
        print("==========================\n")

    def delete_user(self, user_name):
        # 按用户名删除注册用户
        conn = None
        cursor = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            # 参数化删除，避免注入
            delete_sql = "DELETE FROM user WHERE user_name = ?;"
            cursor.execute(delete_sql, (user_name,))
            conn.commit()
            # 判断是否有行被删除
            if cursor.rowcount > 0:
                print(f"用户 [{user_name}] 删除成功！")
                return True
            else:
                print(f"未找到用户 [{user_name}]，删除失败")
                return False
        except Exception as e:
            print(f"删除用户失败: {str(e)}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()
    def delete_all_users(self):
        # 保留表结构，一键清除用户
        conn = None
        cursor = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            # 清空表中所有数据
            cursor.execute("DELETE FROM user;")
            # 重置自增ID
            cursor.execute("DELETE FROM sqlite_sequence WHERE name='user';")
            conn.commit()
            print("所有用户数据已清空！")
            return True
        except Exception as e:
            print(f"清空数据失败: {str(e)}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()